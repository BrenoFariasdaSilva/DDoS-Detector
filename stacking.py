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


if __name__ == "__main__":
    from utils.boot_recovery import maybe_stacking_boot_launch

    maybe_stacking_boot_launch(__file__)


from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from utils import notification_context
from utils.oom_artifact import record_recovery_completion
from utils import dataset_preprocessing as dataset_preprocessing  # noqa: F401 - shared runtime namespace dependency
from utils import dataset_readers as dataset_readers  # noqa: F401 - legacy import
from utils import label_detection as label_detection  # noqa: F401 - legacy import
from utils import file_discovery as file_discovery  # noqa: F401 - legacy import
from utils import feature_names
from utils import resource_reporting
from utils import dataframe_reporting
from utils import runtime_logging
from utils import configuration
import arff as arff  # noqa: F401 - legacy import
import argparse  # For parsing command-line arguments
import ast  # For safely evaluating Python literals
import atexit  # For playing a sound when the program finishes
import concurrent.futures  # For parallel execution
import copy as copy  # noqa: F401 - passed through the existing runtime module
from contextlib import contextmanager  # For scoped cache file locking across threads and processes
import ctypes  # For configuring Linux feature workers to terminate with their coordinator
from utils import runtime_timing
from utils import dataset_paths
from utils import numeric_formatting
from utils import run_metadata
from utils import figure_export
from utils.table_images import (
    preflight_table_images,
    render_table_image,
)  # Shared venv-local browser setup and PNG export
import datetime  # For getting the current date and time
import fcntl as fcntl  # noqa: F401 - passed through the existing runtime module
import gc  # For explicit garbage collection to reclaim memory from deleted objects
import glob as glob  # For file pattern matching  # noqa: F401 - shared runtime namespace dependency
from utils.artifact_integrity import sha256_stream
import hashlib  # Build stable digests for compact classifier metadata
import json  # Import json for handling JSON strings within the CSV
import lightgbm as lgb  # For LightGBM model  # noqa: F401 (runtime dependency)
import math  # For mathematical operations
import matplotlib  # For plotting configuration

matplotlib.use('Agg')  # Use non-interactive backend for server environments
# For creating t-SNE visualization plots; preserve the lightweight CLI bootstrap
import matplotlib.pyplot as plt  # noqa: E402

# For process-isolated explainability execution; preserve the lightweight CLI bootstrap
import multiprocessing as mp  # noqa: E402, F401
import numpy as np  # Import numpy for numerical operations  # noqa: E402 - preserve the lightweight CLI bootstrap

# For Bayesian hyperparameter optimization (AutoML); preserve the lightweight CLI bootstrap; shared runtime
# namespace dependency
import optuna as optuna  # noqa: E402, F401
import os  # For running a command in the terminal  # noqa: E402 - preserve the lightweight CLI bootstrap
import pandas as pd  # Import pandas for data manipulation  # noqa: E402 - preserve the lightweight CLI bootstrap
import pickle  # For loading PCA objects  # noqa: E402 - preserve the lightweight CLI bootstrap
import platform  # For getting the operating system name  # noqa: E402 - preserve the lightweight CLI bootstrap
import psutil  # For verifying system RAM  # noqa: E402 - preserve the lightweight CLI bootstrap

# For queue timeout exceptions from explainability status channels; preserve the lightweight CLI bootstrap
import queue as queue_module  # noqa: E402
import re  # For regular expressions  # noqa: E402 - preserve the lightweight CLI bootstrap
import seaborn as sns  # noqa: E402, F401 - legacy import after CLI bootstrap

# For removing temporary feature-source spill directories; preserve the lightweight CLI bootstrap
import shutil  # noqa: E402

# For selecting the feature-worker parent-death signal; preserve the lightweight CLI bootstrap
import signal  # noqa: E402

# For SHAP explainability analysis; preserve the lightweight CLI bootstrap; shared runtime namespace
# dependency
import shap as shap  # noqa: E402, F401

# For running small system commands (sysctl/wmic); preserve the lightweight CLI bootstrap
import subprocess  # noqa: E402
import sys  # For system-specific parameters and functions  # noqa: E402 - preserve the lightweight CLI bootstrap

# For setting Telegram prefix and device info; preserve the lightweight CLI bootstrap
import telegram_bot as telegram_module  # noqa: E402
import threading  # For low-overhead training RAM sampling  # noqa: E402 - preserve the lightweight CLI bootstrap
import time  # For measuring execution time  # noqa: E402 - preserve the lightweight CLI bootstrap

# For atomic cache file writes using temp-file and rename strategy; preserve the lightweight CLI bootstrap
import tempfile  # noqa: E402

# For formatting and printing exception tracebacks; preserve the lightweight CLI bootstrap
import traceback  # noqa: E402

# Capture optional Python allocation snapshots at phase boundaries; preserve the lightweight CLI bootstrap
import tracemalloc  # noqa: E402

# Generate collision-resistant watcher run identifiers; preserve the lightweight CLI bootstrap
import uuid  # noqa: E402
import yaml  # Import YAML library  # noqa: E402 - preserve the lightweight CLI bootstrap
from colorama import Style  # For terminal text styling  # noqa: E402 - preserve the lightweight CLI bootstrap
from fractions import (  # noqa: E402 - CLI/path bootstrap
    Fraction,
)  # For exact class-proportional synthetic quota arithmetic  # noqa: E402 - preserve the lightweight CLI bootstrap
from joblib import (  # noqa: E402, F401 - shared runtime namespace
    dump,  # shared runtime namespace
    load as load,  # noqa: F401 - shared runtime namespace
    # For exporting and loading trained models and scalers; preserve the lightweight CLI bootstrap; shared
    # runtime namespace dependency
)  # noqa: E402, F401
from classifiers import catalog as classifier_catalog  # noqa: E402 - preserve the lightweight CLI bootstrap
from classifiers import random_forest as random_forest_classifier  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking.gradient_profile import (  # noqa: E402, F401 - shared runtime namespace
    fit_gradient_profiled as fit_gradient_profiled,  # noqa: F401 - shared runtime namespace
)  # noqa: E402, F401 - preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from classifiers.gradient_boosting import (  # noqa: E402, F401 - shared runtime namespace
    fit_exact as fit_gradient_training,  # noqa: F401 - shared runtime namespace
)  # noqa: E402, F401 - preserve the lightweight CLI bootstrap
from utils.stacking.gradient_training import (  # noqa: E402 - CLI/path bootstrap
    validate_gradient_training_workers,
)  # noqa: E402 - preserve the lightweight CLI bootstrap

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from classifiers.gradient_boosting import (  # noqa: E402, F401
    gradient_prediction_rows as gradient_prediction_rows,  # noqa: F401 - shared runtime namespace dependency
    predict_gradient_bounded as predict_gradient_bounded,  # noqa: F401 - shared runtime namespace dependency
)
from utils.stacking.gradient_prediction import (  # noqa: E402 - CLI/path bootstrap
    validate_gradient_prediction_rows,
)  # noqa: E402 - preserve the lightweight CLI bootstrap
from classifiers.knn import predict_exact as predict_knn  # noqa: E402, F401 - preserve the lightweight CLI bootstrap
from classifiers.random_forest import (  # noqa: E402, F401 - shared runtime namespace
    predict_exact as predict_random_forest,  # noqa: F401 - shared runtime namespace
)  # noqa: E402, F401 - preserve the lightweight CLI bootstrap
from utils.stacking.random_forest_prediction import (  # noqa: E402, F401 - CLI bootstrap and existing runtime exports
    resolve_rf_prediction_settings as resolve_rf_prediction_settings,
    validate_rf_prediction_workers,
)  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking.gradient_capacity import (  # noqa: E402, F401 - shared runtime namespace
    gradient_feature_fit_cap as gradient_feature_fit_cap,  # noqa: F401 - shared runtime namespace
)  # noqa: E402, F401 - preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.stacking.worker_resources import (  # noqa: E402 - CLI/path bootstrap
    WorkerResourceSampler,
    worker_instant_snapshot,
)  # noqa: E402 - preserve the lightweight CLI bootstrap

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.stacking.disk_arrays import (  # noqa: E402, F401
    DiskSyntheticSource as DiskSyntheticSource,  # noqa: F401 - shared runtime namespace dependency
    allocate_matrix as allocate_matrix,  # noqa: F401 - shared runtime namespace dependency
    copy_matrix as copy_matrix,  # noqa: F401 - shared runtime namespace dependency
    merge_scaled_training as merge_scaled_training,  # noqa: F401 - shared runtime namespace dependency
)

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.stacking.combined_data import (  # noqa: E402, F401
    CombinedDatasetSession as CombinedDatasetSession,  # noqa: F401 - shared runtime namespace dependency
    CombinedRunSplits as CombinedRunSplits,  # noqa: F401 - shared runtime namespace dependency
    source_signatures as source_signatures,  # noqa: F401 - shared runtime namespace dependency
)

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.stacking.disk_forest import (  # noqa: E402, F401
    DiskForestTrees as DiskForestTrees,  # noqa: F401 - shared runtime namespace dependency
    append_tree as append_tree,  # noqa: F401 - shared runtime namespace dependency
    is_disk_forest,  # shared runtime namespace dependency
    load_classifier_bundle as load_classifier_bundle,  # noqa: F401 - shared runtime namespace dependency
    write_disk_forest_bundle,  # shared runtime namespace dependency
)
from lime.lime_tabular import (  # noqa: E402, F401 - shared runtime namespace
    LimeTabularExplainer as LimeTabularExplainer,  # noqa: F401 - shared runtime namespace
    # Import LIME library; preserve the lightweight CLI bootstrap; shared runtime namespace dependency
)  # noqa: E402, F401
from Logger import (  # noqa: E402 - CLI/path bootstrap
    Logger,
    SAO_PAULO_TIMEZONE_NAME,
)  # For process-safe São Paulo timestamped runtime logging  # noqa: E402 - preserve the lightweight CLI bootstrap
from pathlib import Path  # For handling file paths  # noqa: E402 - preserve the lightweight CLI bootstrap
from scipy.io import (  # noqa: E402, F401 - CLI bootstrap and existing runtime exports
    arff as scipy_arff,  # noqa: F401 - legacy public import
)  # Used to read ARFF files  # noqa: E402 - preserve the lightweight CLI bootstrap
from sklearn.base import (  # noqa: E402, F401 - CLI bootstrap and existing runtime exports
    clone as clone,
)  # Clone estimator prototypes before each atomic fit  # noqa: E402 - preserve the lightweight CLI bootstrap
from zoneinfo import (  # noqa: E402 - CLI/path bootstrap
    ZoneInfo,
)  # Format ETA finish timestamps in Sao Paulo local time  # noqa: E402 - preserve the lightweight CLI bootstrap
from sklearn.decomposition import (  # noqa: E402 - CLI/path bootstrap
    PCA,
)  # For Principal Component Analysis  # noqa: E402 - preserve the lightweight CLI bootstrap

# For ensemble models; preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from sklearn.ensemble import (  # noqa: E402, F401
    ExtraTreesClassifier as ExtraTreesClassifier,  # noqa: F401 - shared runtime namespace dependency
    GradientBoostingClassifier as GradientBoostingClassifier,  # noqa: F401 - shared runtime namespace dependency
    RandomForestClassifier as RandomForestClassifier,  # noqa: F401 - shared runtime namespace dependency
    StackingClassifier,  # shared runtime namespace dependency
)
from sklearn.inspection import (  # noqa: E402, F401 - shared runtime namespace
    permutation_importance as permutation_importance,  # noqa: F401 - shared runtime namespace
    # Import permutation importance; preserve the lightweight CLI bootstrap; shared runtime namespace dependency
)  # noqa: E402, F401
from sklearn.linear_model import (  # noqa: E402, F401 - shared runtime namespace
    LogisticRegression as LogisticRegression,  # noqa: F401 - shared runtime namespace
    # For logistic regression model; preserve the lightweight CLI bootstrap; shared runtime namespace dependency
)  # noqa: E402, F401
from sklearn.manifold import (  # noqa: E402, F401 - shared runtime namespace
    TSNE as TSNE,  # noqa: F401 - shared runtime namespace
    # For t-SNE dimensionality reduction; preserve the lightweight CLI bootstrap; shared runtime namespace
    # dependency
)  # noqa: E402, F401

# For performance metrics; preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from sklearn.metrics import (  # noqa: E402, F401
    accuracy_score,  # shared runtime namespace dependency
    classification_report,  # shared runtime namespace dependency
    confusion_matrix,  # shared runtime namespace dependency
    f1_score,  # shared runtime namespace dependency
    precision_score,  # shared runtime namespace dependency
    recall_score,  # shared runtime namespace dependency
    roc_auc_score as roc_auc_score,  # noqa: F401 - shared runtime namespace dependency
)
from sklearn.model_selection import (  # noqa: E402, F401 - CLI bootstrap and existing runtime exports
    StratifiedKFold as StratifiedKFold,
    train_test_split,
)  # For splitting the dataset and CV  # noqa: E402 - preserve the lightweight CLI bootstrap

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from sklearn.neighbors import (  # noqa: E402, F401
    KNeighborsClassifier as KNeighborsClassifier,  # noqa: F401 - shared runtime namespace dependency
    NearestCentroid as NearestCentroid,  # noqa: F401 - shared runtime namespace dependency
)  # For k-nearest neighbors model
from sklearn.neural_network import (  # noqa: E402, F401 - shared runtime namespace
    MLPClassifier as MLPClassifier,  # noqa: F401 - shared runtime namespace
    # For neural network model; preserve the lightweight CLI bootstrap; shared runtime namespace dependency
)  # noqa: E402, F401
from sklearn.preprocessing import (  # noqa: E402 - CLI/path bootstrap
    LabelEncoder,
    StandardScaler,
)  # For label encoding and feature scaling  # noqa: E402 - preserve the lightweight CLI bootstrap
from sklearn.svm import (  # noqa: E402, F401 - shared runtime namespace
    SVC as SVC,  # noqa: F401 - shared runtime namespace
    # For Support Vector Machine model; preserve the lightweight CLI bootstrap; shared runtime namespace
    # dependency
)  # noqa: E402, F401
from sklearn.tree import (  # noqa: E402, F401 - shared runtime namespace
    DecisionTreeClassifier as DecisionTreeClassifier,  # noqa: F401 - shared runtime namespace
    # For Decision Tree classifier model; preserve the lightweight CLI bootstrap; shared runtime namespace
    # dependency
)  # noqa: E402, F401

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from telegram_bot import (  # noqa: E402, F401
    TelegramBot,  # shared runtime namespace dependency
    accept_telegram_message as accept_telegram_message,
    send_exception_via_telegram,  # shared runtime namespace dependency
    send_telegram_message,  # shared runtime namespace dependency
    setup_global_exception_hook,  # noqa: F401 - shared runtime namespace dependency
)  # For sending progress messages to Telegram

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from threadpoolctl import (  # noqa: E402, F401
    threadpool_limits as threadpool_limits,  # noqa: F401 - shared runtime namespace dependency
)  # For narrowly limiting BLAS and OpenMP threads during feature extraction
from collections.abc import Mapping  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.runtime_progress import (  # noqa: E402 - CLI/path bootstrap
    DurableTqdm as tqdm,
)  # For progress bars  # noqa: E402 - preserve the lightweight CLI bootstrap

# For optional and collection typing hints.; preserve the lightweight CLI bootstrap; shared runtime
# namespace dependency
from typing import (  # noqa: E402, F401
    Any,  # shared runtime namespace dependency
    Callable,  # shared runtime namespace dependency
    Dict,  # shared runtime namespace dependency
    Iterator,  # shared runtime namespace dependency
    Optional,  # shared runtime namespace dependency
    List,  # shared runtime namespace dependency
    Set as Set,  # noqa: F401 - shared runtime namespace dependency
    Tuple,  # shared runtime namespace dependency
    cast,  # Preserve existing annotations.   - shared runtime namespace dependency
)
from xgboost import (  # noqa: E402, F401 - shared runtime namespace
    XGBClassifier as XGBClassifier,  # noqa: F401 - shared runtime namespace
    # For XGBoost classifier; preserve the lightweight CLI bootstrap; shared runtime namespace dependency
)  # noqa: E402, F401

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from ft_transformer import (  # noqa: E402, F401
    FTTransformerClassifier as FTTransformerClassifier,  # noqa: F401 - shared runtime namespace dependency
)  # Import the standalone sklearn-compatible FT-Transformer classifier

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from tabular_resnet import (  # noqa: E402, F401
    TabularResNetClassifier as TabularResNetClassifier,  # noqa: F401 - shared runtime namespace dependency
)  # Import the standalone sklearn-compatible Tabular ResNet classifier
from resnet18 import (  # noqa: E402, F401 - preserve the lightweight CLI bootstrap; shared runtime namespace dependency
    ResNet18Classifier as ResNet18Classifier,  # noqa: F401 - shared runtime namespace dependency
)  # Import the standalone sklearn-compatible one-dimensional ResNet18 classifier

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from autoencoder import (  # noqa: E402, F401
    AutoencoderClassifier as AutoencoderClassifier,  # noqa: F401 - shared runtime namespace dependency
)  # Import the standalone sklearn-compatible supervised Autoencoder classifier
from lstm import (  # noqa: E402, F401 - preserve the lightweight CLI bootstrap; shared runtime namespace dependency
    LSTMClassifier as LSTMClassifier,  # noqa: F401 - shared runtime namespace dependency
)  # Import the standalone sklearn-compatible supervised LSTM sequence classifier

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from training_progress import (  # noqa: E402, F401
    DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES,  # shared runtime namespace dependency
    TrainingProgress,  # shared runtime namespace dependency
    XGBoostProgressCallback as XGBoostProgressCallback,  # noqa: F401 - shared runtime namespace dependency
    format_training_combination_fields,  # shared runtime namespace dependency
    # shared runtime namespace dependency
    format_training_combination_prefix as format_training_combination_prefix,  # noqa: F401
    format_training_feature_set,  # shared runtime namespace dependency
    interactive_terminal_attached,  # shared runtime namespace dependency
)  # Import reusable training progress infrastructure.

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.stacking.shap import (  # noqa: E402, F401
    # shared runtime namespace dependency
    aggregate_mean_shap_importance as aggregate_mean_shap_importance,  # noqa: F401
    build_kernel_explainer,  # noqa: F401 - shared runtime namespace dependency
    # shared runtime namespace dependency
    build_shap_progress_description as build_shap_progress_description,  # noqa: F401
    # shared runtime namespace dependency
    compute_shap_values_with_context as compute_shap_values_with_context,  # noqa: F401
    create_shap_progress_wrapper,  # noqa: F401 - shared runtime namespace dependency
    describe_raw_shap_result,  # noqa: F401 - shared runtime namespace dependency
    get_shap_prediction_function as get_shap_prediction_function,  # noqa: F401 - shared runtime namespace dependency
    normalize_shap_output as normalize_shap_output,  # noqa: F401 - shared runtime namespace dependency
    resolve_model_class_count as resolve_model_class_count,  # noqa: F401 - shared runtime namespace dependency
    resolve_shap_progress_target,  # noqa: F401 - shared runtime namespace dependency
    sample_shap_test_data as sample_shap_test_data,  # noqa: F401 - shared runtime namespace dependency
    select_shap_explainer as select_shap_explainer,  # noqa: F401 - shared runtime namespace dependency
    supports_predict_proba,  # noqa: F401 - shared runtime namespace dependency
)  # Re-export stateless SHAP utilities.

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.hpo_stacking import (  # noqa: E402, F401
    SCOPED as HPO_SCOPED,  # noqa: F401 - shared runtime namespace dependency
    DEFAULT_POLICY as HPO_DEFAULT_POLICY,  # shared runtime namespace dependency
    SCOPED_POLICIES as HPO_SCOPED_POLICIES,  # shared runtime namespace dependency
    POLICIES as HPO_POLICIES,  # shared runtime namespace dependency
    active_context as hpo_active_context,  # noqa: F401 - shared runtime namespace dependency
    read_rows as read_hpo_rows,  # shared runtime namespace dependency
    select_scoped_rows as select_scoped_rows,  # noqa: F401 - shared runtime namespace dependency
    audited_pca_count as audited_pca_count,  # noqa: F401 - shared runtime namespace dependency
    parameter_sources as parameter_sources,  # noqa: F401 - shared runtime namespace dependency
    result_sources,  # shared runtime namespace dependency
    read_legacy_rows,  # shared runtime namespace dependency
    legacy_context as legacy_context,  # noqa: F401 - shared runtime namespace dependency
    scope_legacy_models as scope_legacy_models,  # noqa: F401 - shared runtime namespace dependency
)
from utils.stacking import individual_evaluation  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import feature_artifact_loading  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import automl_pipeline  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import memory_lifecycle  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import model_retention  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking.model_retention import (  # noqa: E402, F401 - CLI bootstrap and existing runtime exports
    completed_classifier_requires_retention as completed_classifier_requires_retention,
)
from utils.stacking import notification_coordinator  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import runtime_recovery  # noqa: E402 - preserve the lightweight CLI bootstrap

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.stacking.runtime_recovery import (  # noqa: E402, F401
    # shared runtime namespace dependency
    create_feature_process_runtime_skip_state as create_feature_process_runtime_skip_state,  # noqa: F401
)
from utils.stacking.runtime_recovery import (  # noqa: E402, F401 - shared runtime namespace
    mark_feature_process_runtime_skip as mark_feature_process_runtime_skip,  # noqa: F401 - shared runtime namespace
)  # noqa: E402, F401 - preserve the lightweight CLI bootstrap; shared runtime namespace dependency

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.stacking.runtime_recovery import (  # noqa: E402, F401
    # shared runtime namespace dependency
    feature_process_runtime_skip_requested as feature_process_runtime_skip_requested,  # noqa: F401
)
from utils.stacking import experiment_transaction  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import combined_orchestration  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import dataset_evaluation  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import worker_lifecycle  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import classifier_execution  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import reporting_pipeline  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import explainability_pipeline  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import model_artifacts  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import cache_storage  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import path_orchestration  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import run_storage  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import preprocessing_pipeline  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import defaults  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import cli_config  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import pending_sort  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import pending_metric_order  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import dataset_metadata  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import notifications  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import feature_sets  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import augmentation_selection  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import evaluation_metrics  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import result_serialization  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import worker_status  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import runtime_planning  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import run_eta  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import feature_matrix_preparation  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import run_configuration  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import final_file_storage  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import result_metadata  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import classifier_result_reporting  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import worker_events  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import worker_admission  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import experiment_timings  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import best_result_messages  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import worker_experiment_planning  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import worker_planning_history  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import classifier_hyperparameters  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import pca_artifact_validation  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import model_artifact_identity  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import cache_identity  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import confusion_matrix_publication  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import saved_evaluation_evidence  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import historical_model_recovery  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import dataset_discovery  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import dataset_combination  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import synthetic_inputs  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import feature_visualization  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import input_formats  # noqa: E402 - preserve the lightweight CLI bootstrap
from utils.stacking import artifact_context as artifact_context  # noqa: E402 - preserve the lightweight CLI bootstrap

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.stacking.planning import (  # noqa: E402, F401
    models_for_feature as models_for_feature,  # noqa: F401 - shared runtime namespace dependency
    FEATURE_SET_WORKER_KEYS,  # shared runtime namespace dependency
    build_evaluation_plan as build_evaluation_plan,  # noqa: F401 - shared runtime namespace dependency
    # shared runtime namespace dependency
    build_feature_process_metadata as build_feature_process_metadata,  # noqa: F401
    resolve_feature_set_worker_key,  # shared runtime namespace dependency
    # shared runtime namespace dependency
    retain_stacking_classifier_plan as retain_stacking_classifier_plan,  # noqa: F401
)  # Re-export pure evaluation planning utilities.

# Generate derived cross-run cache statistics outside stacking.py.; preserve the lightweight CLI bootstrap;
# shared runtime namespace dependency
from utils.stacking.run_metrics import (  # noqa: E402, F401
    # Import the utility-owned summary writer.; shared runtime namespace dependency
    write_run_metrics_summary as write_run_metrics_summary,  # noqa: F401
)
from utils.execution_identity import (  # noqa: E402 - preserve the lightweight CLI bootstrap
    assign_execution_id,
    ensure_execution_id,
)  # For one top-level execution identity shared with workers

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from classifiers.lstm import (  # noqa: E402, F401
    extract_lstm_row_metadata as extract_lstm_row_metadata,  # noqa: F401 - shared runtime namespace dependency
    # shared runtime namespace dependency
    prepare_lstm_sequence_evaluation_inputs as prepare_lstm_sequence_evaluation_inputs,  # noqa: F401
)  # noqa: E402

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.lstm_sequences import (  # noqa: E402, F401
    LSTMSequenceMetadataError as LSTMSequenceMetadataError,  # noqa: F401 - shared runtime namespace dependency
    build_lstm_sequence_windows as build_lstm_sequence_windows,  # noqa: F401 - shared runtime namespace dependency
)  # Build verified partition-local LSTM windows.

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.oom_restart import (  # noqa: E402, F401
    AUTO_RESTART_ATTEMPT_ENV as AUTO_RESTART_ATTEMPT_ENV,  # noqa: F401 - shared runtime namespace dependency
    capture_oom_baseline as capture_oom_baseline,  # noqa: F401 - shared runtime namespace dependency
    oom_kill_delta as oom_kill_delta,  # noqa: F401 - shared runtime namespace dependency
    next_restart_attempt as next_restart_attempt,  # noqa: F401 - shared runtime namespace dependency
    capture_execution_context as capture_execution_context,  # noqa: F401 - shared runtime namespace dependency
    schedule_detached_restart as schedule_detached_restart,  # noqa: F401 - shared runtime namespace dependency
    # shared runtime namespace dependency
)  # Import focused OOM restart planning utilities.
from utils.oom_policy import resolve_restart_policy  # noqa: E402, F401 - live runtime namespace
from utils.stacking.oom_recovery import (  # noqa: E402, F401
    build_exact_oom_skip_rule as build_exact_oom_skip_rule,
    transform_argv_with_skip_rule as transform_argv_with_skip_rule,
)
from utils.process_name import (  # noqa: E402 - preserve the lightweight CLI bootstrap
    resolve_runtime_process_name,
    set_runtime_process_name,
)  # Apply optional htop-visible process identities.

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.runtime_registry import (  # noqa: E402, F401
    ACTIVE as REGISTRY_ACTIVE,  # noqa: F401 - shared runtime namespace dependency
    COMPLETED as REGISTRY_COMPLETED,  # noqa: F401 - shared runtime namespace dependency
    FAILED as REGISTRY_FAILED,  # noqa: F401 - shared runtime namespace dependency
    RUNTIME_COMBINATION_REGISTRY,  # shared runtime namespace dependency
    SKIPPED as REGISTRY_SKIPPED,  # noqa: F401 - shared runtime namespace dependency
    STARTING as REGISTRY_STARTING,  # noqa: F401 - shared runtime namespace dependency
)  # Track runtime combination lifecycle in the coordinator.  # noqa: F401 (live domain collaborators)

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.skip_combinations import (  # noqa: E402, F401
    apply_only_combination_rules as apply_only_combination_rules,  # noqa: F401 - shared runtime namespace dependency
    apply_skip_combination_rules as apply_skip_combination_rules,  # noqa: F401 - shared runtime namespace dependency
    build_alias_lookup,  # shared runtime namespace dependency
    compile_only_combination_rules,  # shared runtime namespace dependency
    compile_skip_combination_rules,  # shared runtime namespace dependency
    filter_models_for_plan_group as filter_models_for_plan_group,  # noqa: F401 - shared runtime namespace dependency
    format_only_rules_for_info as format_only_rules_for_info,  # noqa: F401 - shared runtime namespace dependency
    format_only_summary_line as format_only_summary_line,  # noqa: F401 - shared runtime namespace dependency
    format_skip_rule_match_lines as format_skip_rule_match_lines,  # noqa: F401 - shared runtime namespace dependency
    format_skip_rules_for_info as format_skip_rules_for_info,  # noqa: F401 - shared runtime namespace dependency
    # shared runtime namespace dependency
    format_skip_rules_for_telegram as format_skip_rules_for_telegram,  # noqa: F401
    format_skip_summary_line as format_skip_summary_line,  # noqa: F401 - shared runtime namespace dependency
    # shared runtime namespace dependency
    normalize_plan_augmentation_ratio as normalize_plan_augmentation_ratio,  # noqa: F401
)  # Import reusable combination-rule parsing and plan filtering.

# preserve the lightweight CLI bootstrap; shared runtime namespace dependency
from utils.telegram_control import (  # noqa: E402, F401
    format_skip_ack as format_skip_ack,  # noqa: F401 - shared runtime namespace dependency
    parse_skip_command as parse_skip_command,  # noqa: F401 - shared runtime namespace dependency
)  # Parse strict Telegram runtime control commands.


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
CONFIG: dict[str, Any] = {}  # Will be initialized by initialize_config() - holds all runtime settings

# Telegram Bot Setup:
TELEGRAM_BOT = None  # Global Telegram bot instance (initialized in setup_telegram_bot)
STACKING_FAILURE_TELEGRAM_IDENTITIES: set[str] = (
    set()
)  # Track failure Telegram identities already emitted in this process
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
MEMORY_WATCHER_PROCESS: Optional[subprocess.Popen] = (
    None  # Holds the single watcher sidecar process for this stacking run
)
MEMORY_WATCHER_RUN_DIR: Optional[str] = None  # Holds the unique watcher output directory for this stacking run
MEMORY_WATCHER_PHASE_STATE_PATH: Optional[str] = None  # Holds the atomic phase-state path shared with the watcher
MEMORY_WATCHER_EVENT_COUNTER = 0  # Counts emitted phase-state events for watcher ordering
MEMORY_WATCHER_TRACEMALLOC_PREVIOUS: Optional[tracemalloc.Snapshot] = (
    None  # Holds previous tracemalloc snapshot for concise diffs
)
MEMORY_WATCHER_FINALIZED = False  # Prevents duplicate terminal watcher events
FEATURE_SOURCE_TEMP_DIRS: set = set()  # Tracks temporary feature-source directories created by this process
CACHE_THREAD_LOCKS: dict = {}  # Stores process-local cache locks by normalized destination path
CACHE_THREAD_LOCKS_GUARD = threading.Lock()  # Serializes process-local cache lock creation
LSTM_SOURCE_FILE_COLUMN = (  # Reserved nonnumeric source identity for verified LSTM windows.
    "__stacking_lstm_source_file"
)
LSTM_ROW_ORDER_COLUMN = "__stacking_lstm_row_order"  # Reserved nonnumeric row chronology for verified LSTM windows.
COOPERATIVE_CANCEL_CLASSIFIERS = {
    "XGBoost",
    "LightGBM",
    "Gradient Boosting",
    "FT-Transformer",
    "Tabular ResNet",
    "ResNet18",
    "AutoEncoder",
    "LSTM",
}  # Classifiers with public training boundaries used for active Telegram skip.
PHASE_RUNTIME_COLUMNS = [
    "preprocessing_time_s",
    "feature_selection_time_s",
    "hyperparameter_optimization_time_s",
    "training_time_s",
    "inference_time_s",
]  # Define phase runtime result columns in seconds.
HISTORICAL_MODEL_RECOVERY_OUTCOMES: dict = (
    {}
)  # Memoize successful and rejected historical model recovery outcomes for this process.
HISTORICAL_EVALUATION_SPLITS: dict = (
    {}
)  # Reuse lightweight historical test indices and encoded labels for this process.
HISTORICAL_MODEL_ARTIFACT_METADATA: dict = (
    {}
)  # Reuse dataset-local model metadata discovered after relevant cache rows are loaded.
HISTORICAL_MODEL_PROVENANCE_ATTEMPTS: set = (
    set()
)  # Prevent repeated metadata-only recovery attempts for the same loaded historical result.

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


def assert_predictive_feature_schema(
    feature_names: Any, context: str, expected_width: Optional[int] = None
) -> List[Any]:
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
        if not isinstance(parsed, list) or not all(
            isinstance(name, str) for name in parsed
        ):  # Require a genuine ordered name list.
            continue  # Retain unrelated serialized values unchanged.
        features = feature_columns_without_lstm_metadata(parsed)  # Exclude only the two reserved LSTM metadata names.
        if len(features) == len(parsed):  # Avoid rewriting unaffected historical feature fields.
            continue  # Preserve original field representation.
        reported_count: Any = normalized.get("n_features")  # Read the historical measured feature count.
        try:  # Require a trustworthy count before rewriting an existing completed result.
            numeric_count = int(reported_count)  # Interpret the count without changing it.
        except (ValueError, TypeError, OverflowError):  # Leave ambiguous historical rows unchanged.
            continue  # Do not fabricate a feature count.
        if numeric_count != len(features):  # A model may actually have consumed the metadata columns.
            continue  # Preserve incompatible historical results for explicit investigation.
        normalized[column] = (
            json.dumps(features) if isinstance(raw, str) else features
        )  # Preserve the serialized field type.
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
    """Delegate to :func:`memory_lifecycle.get_memory_watcher_config` using the active domain dependencies."""
    return memory_lifecycle.get_memory_watcher_config(
        config,
        _runtime=sys.modules[__name__],
    )


def memory_watcher_enabled(config: Optional[dict] = None) -> bool:  # Resolve watcher enabled flag
    """Delegate to :func:`memory_lifecycle.memory_watcher_enabled` using the active domain dependencies."""
    return memory_lifecycle.memory_watcher_enabled(
        config,
        _runtime=sys.modules[__name__],
    )


def sanitize_memory_watcher_value(value: Any, depth: int = 0) -> Any:  # Normalize compact watcher metadata
    """Delegate to :func:`memory_lifecycle.sanitize_memory_watcher_value` using the active domain dependencies."""
    return memory_lifecycle.sanitize_memory_watcher_value(
        value,
        depth,
        _runtime=sys.modules[__name__],
    )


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
        params = (
            model.get_params(deep=False) if hasattr(model, "get_params") else {}
        )  # Read shallow parameters when available
        normalized = sanitize_memory_watcher_value(params)  # Normalize parameter values for JSON
        encoded = json.dumps(normalized, sort_keys=True, default=str)  # Serialize normalized parameters
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()  # Compute stable parameter digest
        return {
            "digest": digest,
            "parameter_count": len(params) if isinstance(params, dict) else None,
        }  # Return compact digest metadata
    except Exception as exc:  # Keep diagnostics from interrupting training
        digest = hashlib.sha256(
            str(model).encode("utf-8", errors="replace")
        ).hexdigest()  # Compute fallback digest from model string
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
        interval_seconds,
        read_system_ram_percent,
        sample_training_ram_usage,
        threading,
    )


def stop_training_ram_monitor(monitor: Optional[dict]) -> dict:
    """
    Stop RAM sampling and summarize one classifier training period.

    :param monitor: Monitor state dictionary returned by start_training_ram_monitor.
    :return: Dictionary containing latest, average, sample count, and thread state.
    """

    return resource_reporting.stop_ram_monitor(
        monitor,
        read_system_ram_percent,
        TRAINING_RAM_SAMPLE_INTERVAL_SECONDS,
        threading,
    )


def log_training_phase(
    feature_set: Optional[str],
    classifier_name: str,
    phase: str,
    status: str,
    hyperparameters_enabled: Optional[bool] = None,
    augmentation_ratio: Optional[float] = None,
) -> None:  # Emit one durable classifier phase record
    """
    Emit one classifier lifecycle phase record to the active logger.

    :param feature_set: Feature-set name or artifact label.
    :param classifier_name: Classifier identity shown in progress output.
    :param phase: Lifecycle phase name.
    :param status: Current phase status.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active, or None outside an evaluation
        combination.
    :param augmentation_ratio: Authoritative augmentation ratio, or None for original data.
    :return: None.
    """

    try:  # Keep lifecycle reporting failures from affecting classifier execution.
        if (
            hyperparameters_enabled is not None and str(status) == "Started"
        ):  # Suppress normal combination-start phase rows in favor of recurring active ETA rows.
            return  # Preserve standalone AutoML phase starts while hiding classifier-combination start chatter.
        feature_label = format_training_feature_set(feature_set)  # Normalize the feature-set label for detached logs.
        combination_fields = format_training_combination_fields(
            hyperparameters_enabled, augmentation_ratio
        )  # Format explicit evaluation metadata when supplied.
        resource_suffix = format_training_resource_suffix(
            worker_instant_snapshot(), allow_worker_cpu=False
        )  # Resolve already-collected resource suffix.
        print(
            f"[TRAINING] Feature Set: {feature_label} | Classifier: {classifier_name}{combination_fields} | Phase:"
            f" {phase} | Status: {status} | PID: {os.getpid()}{resource_suffix}"
        )  # Write one contextual newline-delimited phase record.
        sys.stdout.flush()  # Flush the phase record immediately for detached SSH runs.
    except Exception:  # Ignore an unavailable output stream during lifecycle reporting.
        return  # Preserve the caller's training, prediction, metric, or persistence semantics.


def build_training_progress(
    feature_set: Optional[str],
    classifier_name: str,
    total_units: Optional[int] = None,
    unit_label: Optional[str] = None,
    heartbeat: bool = False,
    config: Optional[dict] = None,
    hyperparameters_enabled: Optional[bool] = None,
    augmentation_ratio: Optional[float] = None,
    eta_callback: Optional[Callable[[str, Optional[float]], None]] = None,
    estimated_total_seconds: Optional[float] = None,
    local_combination_index: Optional[int] = None,
    local_combination_total: Optional[int] = None,
    active_workers_callback: Optional[Callable[[], str]] = None,
    previous_run_duration_label: str = "unavailable",
    eta_pending_run_experiments_label: str = "unavailable",
) -> TrainingProgress:  # Build one progress scope from experiment context
    """
    Build one reusable training progress scope from experiment configuration.

    :param feature_set: Feature-set name or artifact label.
    :param classifier_name: Classifier identity shown in progress output.
    :param total_units: Exact public training-unit total when available.
    :param unit_label: Public training-unit label when available.
    :param heartbeat: Whether to emit low-frequency active heartbeats.
    :param config: Configuration dictionary using global CONFIG when None.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active, or None outside an evaluation
        combination.
    :param augmentation_ratio: Authoritative augmentation ratio, or None for original data.
    :param eta_callback: Optional callback receiving the first emitted nonfinal ETA label.
    :param estimated_total_seconds: Optional historical total duration for heartbeat-only ETA.
    :param previous_run_duration_label: Persisted earlier run duration label.
    :param eta_pending_run_experiments_label: Historical duration sum for pending run experiments.
    :return: Configured TrainingProgress instance.
    """

    active_config = (
        config if config is not None else CONFIG
    )  # Resolve experiment configuration without exposing it to the reusable module.
    configured_minutes = (
        active_config.get("evaluation", {}).get(
            "training_progress_interval_minutes", DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES
        )
        if isinstance(active_config, dict)
        else DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES
    )  # Read the single minutes-based progress interval with the built-in fallback.
    interval_minutes = validate_training_progress_interval_minutes(
        configured_minutes
    )  # Validate direct and merged runtime configurations at the reporter boundary.
    interval_seconds = (
        interval_minutes * 60.0
    )  # Convert minutes to seconds once before entering the seconds-based timing implementation.
    resource_sampler = WorkerResourceSampler()

    def resource_suffix_callback():
        return f"{active_workers_callback() if active_workers_callback is not None else ''}{
                format_training_resource_suffix(resource_sampler.sample(), allow_worker_cpu=True)
            }"  # Read active worker count and already-collected resource data for progress rows.

    return TrainingProgress(
        feature_set,
        classifier_name,
        calculate_execution_time,
        output_stream=sys.stdout,
        total_units=total_units,
        unit_label=unit_label,
        heartbeat=heartbeat,
        report_interval_seconds=interval_seconds,
        hyperparameters_enabled=hyperparameters_enabled,
        augmentation_ratio=augmentation_ratio,
        eta_callback=eta_callback,
        resource_suffix_callback=resource_suffix_callback,
        estimated_finish_suffix_callback=format_estimated_finish_time_suffix,
        estimated_total_seconds=estimated_total_seconds,
        local_combination_index=local_combination_index,
        local_combination_total=local_combination_total,
        previous_run_duration_label=previous_run_duration_label,
        eta_pending_run_experiments_label=eta_pending_run_experiments_label,
    )  # Pass required progress and combination context explicitly.


get_random_forest_tree_memory = random_forest_classifier.get_random_forest_tree_memory


def fit_classifier_with_progress(
    model: Any,
    X_train: Any,
    y_train: Any,
    feature_set: Optional[str],
    classifier_name: str,
    config: Optional[dict] = None,
    fit_kwargs: Optional[dict] = None,
    hyperparameters_enabled: Optional[bool] = None,
    augmentation_ratio: Optional[float] = None,
    eta_callback: Optional[Callable[[str, Optional[float]], None]] = None,
    estimated_total_seconds: Optional[float] = None,
    cancellation_checker: Optional[Callable[[], bool]] = None,
    local_combination_index: Optional[int] = None,
    local_combination_total: Optional[int] = None,
    active_workers_callback: Optional[Callable[[], str]] = None,
    previous_run_duration_label: str = "unavailable",
    eta_pending_run_experiments_label: str = "unavailable",
    forest_dataset_file: Optional[str] = None,
) -> Any:  # Fit one estimator with safe progress reporting
    """Delegate to :func:`classifier_execution.fit_classifier_with_progress` with the active runtime."""
    return classifier_execution.fit_classifier_with_progress(
        model,
        X_train,
        y_train,
        feature_set,
        classifier_name,
        config,
        fit_kwargs,
        hyperparameters_enabled,
        augmentation_ratio,
        eta_callback,
        estimated_total_seconds,
        cancellation_checker,
        local_combination_index,
        local_combination_total,
        active_workers_callback,
        previous_run_duration_label,
        eta_pending_run_experiments_label,
        forest_dataset_file,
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


def read_latest_training_resource_snapshot(
    config: Optional[dict] = None,
) -> dict:  # Read the newest watcher resource row without sampling.
    """
    Read the newest already-collected watcher resource row.

    :param config: Runtime configuration dictionary.
    :return: Latest resource snapshot mapping, or an empty mapping.
    """

    try:  # Keep resource suffix retrieval best-effort.
        cfg = (
            config if isinstance(config, dict) else CONFIG
        )  # Resolve active configuration without requiring callers to pass it.
        watcher_cfg = cfg.get("memory_watcher", {}) if isinstance(cfg, dict) else {}  # Read watcher configuration.
        run_dir = (
            watcher_cfg.get("run_directory") or MEMORY_WATCHER_RUN_DIR
        )  # Resolve existing watcher output directory.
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


def format_training_resource_suffix(
    snapshot: Optional[dict] = None, allow_worker_cpu: bool = True
) -> str:  # Format compact training resource suffix.
    """
    Format the compact training resource suffix from an existing snapshot.

    :param snapshot: Already-collected resource snapshot.
    :param allow_worker_cpu: Whether worker CPU should be displayed when present.
    :return: Delimiter-prefixed resource suffix.
    """

    return resource_reporting.stacking_suffix(
        snapshot,
        allow_worker_cpu,
        resolve=resolve_training_resource_value,
        percent=format_training_resource_percent,
        gib=format_training_resource_gib,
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
        eta_seconds,
        datetime_module=datetime,
        zone_info=ZoneInfo,
        timezone_name=SAO_PAULO_TIMEZONE_NAME,
    )


def build_memory_phase_metadata(
    config: Optional[dict] = None, **metadata: Any
) -> dict:  # Build compact phase-state metadata
    """Delegate to :func:`memory_lifecycle.build_memory_phase_metadata` using the active domain dependencies."""
    return memory_lifecycle.build_memory_phase_metadata(
        config,
        metadata,
        _runtime=sys.modules[__name__],
    )


def write_memory_tracemalloc_report(
    phase: str, event_id: int, config: Optional[dict] = None
) -> None:  # Write optional tracemalloc report
    """Delegate to :func:`memory_lifecycle.write_memory_tracemalloc_report` using the active domain dependencies."""
    return memory_lifecycle.write_memory_tracemalloc_report(
        phase,
        event_id,
        config,
        _runtime=sys.modules[__name__],
    )


def write_memory_phase_event(
    phase: str, config: Optional[dict] = None, **metadata: Any
) -> None:  # Write atomic phase-state event
    """Delegate to :func:`memory_lifecycle.write_memory_phase_event` using the active domain dependencies."""
    return memory_lifecycle.write_memory_phase_event(
        phase,
        config,
        metadata,
        _runtime=sys.modules[__name__],
    )


def create_memory_watcher_run_directory(
    config: Optional[dict] = None,
) -> Optional[str]:  # Create unique watcher run directory
    """Delegate to :func:`memory_lifecycle.create_memory_watcher_run_directory` using the active domain dependencies."""
    return memory_lifecycle.create_memory_watcher_run_directory(
        config,
        _runtime=sys.modules[__name__],
    )


def start_memory_watcher(
    config: Optional[dict] = None,
) -> Optional[subprocess.Popen]:  # Start one watcher sidecar for this run
    """Delegate to :func:`memory_lifecycle.start_memory_watcher` using the active domain dependencies."""
    return memory_lifecycle.start_memory_watcher(
        config,
        _runtime=sys.modules[__name__],
    )


def finalize_memory_watcher(
    config: Optional[dict] = None, phase: str = "normal_completion", **metadata: Any
) -> None:  # Publish terminal watcher phase
    """Delegate to :func:`memory_lifecycle.finalize_memory_watcher` using the active domain dependencies."""
    return memory_lifecycle.finalize_memory_watcher(
        config,
        phase,
        metadata,
        _runtime=sys.modules[__name__],
    )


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

    return dataset_discovery.resolve_canonical_dataset_identity(dataset_path, is_directory)


def build_filename_safe_dataset_identity(dataset_identity: str) -> str:
    """
    Build filename-safe text from a dataset identity.

    :param dataset_identity: Canonical dataset identity path.
    :return: Filename-safe dataset identity text.
    """

    return dataset_discovery.build_filename_safe_dataset_identity(dataset_identity)


def resolve_combined_files_dataset_identity(original_files_list: List[str]) -> str:
    """
    Resolve combined-files dataset directory identity.

    :param original_files_list: Source file paths used by combined-files mode.
    :return: Canonical combined dataset directory identity.
    """

    if not original_files_list:  # Require source files to derive a combined directory identity.
        raise ValueError(
            "Combined files dataset identity requires at least one source file"
        )  # Raise explicit combined identity failure.
    source_directories = [
        os.path.dirname(os.path.abspath(str(file_path))) for file_path in original_files_list
    ]  # Resolve source directories without changing file order.
    combined_directory = os.path.commonpath(
        source_directories
    )  # Resolve the shared dataset directory from active source files.
    return resolve_canonical_dataset_identity(combined_directory, True)  # Return canonical directory identity.


def get_stacking_output_dir(dataset_file_path: str, config: dict) -> str:
    """
    Get the output directory for stacking results based on the dataset file or directory path and configuration.

    :param dataset_file_path: The path to the dataset file or directory being processed
    :param config: The configuration dictionary containing the stacking results directory setting
    :return: The resolved path to the stacking results directory for the given dataset
    """

    return dataset_discovery.get_stacking_output_dir(
        dataset_file_path, config, resolve_dataset_root_path=resolve_dataset_root_path
    )


def validate_output_path(base_dir: str, target_path: str) -> None:
    """
    Validate that the target_path is safely within the base_dir to prevent directory traversal issues.

    :param base_dir: The base directory that should contain the target path
    :param target_path: The target path to validate
    :return: None
    """

    dataset_discovery.validate_output_path(base_dir, target_path)


def parse_cli_args():
    """
    Parse command-line arguments for stacking pipeline.

    :return: Namespace object containing parsed arguments
    """

    try:
        parser = argparse.ArgumentParser(
            description=(
                "Run stacking classifier evaluation pipeline with optional AutoML and data augmentation testing."
            )
        )  # Create argument parser
        parser.add_argument("--config", type=str, default=None, help="Path to config.yaml file")
        parser.add_argument(
            "--gb-profile-dir",
            default=None,
            help="Opt-in Gradient Boosting profile directory outside experiment caches",
        )
        parser.add_argument(
            "--gb-detailed-profile", action="store_true", default=None, help="Enable diagnostic cProfile for GB fits"
        )
        parser.add_argument(
            "--gb-training-workers",
            type=validate_gradient_training_workers,
            default=None,
            help="Exact multiclass GB tree worker cap: auto (default), 0/1 native, 2-4 explicit cap",
        )
        parser.add_argument(
            "--gb-prediction-block-rows",
            type=validate_gradient_prediction_rows,
            default=None,
            help="Serial GB inference: auto (default, eligible cache-sized blocks), positive row count, or 0 (native)",
        )
        parser.add_argument(
            "--rf-prediction-workers",
            type=validate_rf_prediction_workers,
            default=None,
            help=(
                "Random Forest inference worker cap: auto (default, up to 4), 0/1 native, 2-8 resource-admitted cap;"
                " does not change fitting"
            ),
        )
        rf_profile_group = parser.add_mutually_exclusive_group()
        rf_profile_group.add_argument(
            "--rf-profile",
            dest="rf_profile",
            action="store_true",
            help="Log Random Forest inference admission and timing",
        )
        rf_profile_group.add_argument(
            "--no-rf-profile",
            dest="rf_profile",
            action="store_false",
            help="Disable Random Forest inference diagnostics",
        )
        parser.set_defaults(rf_profile=None)
        parser.add_argument(
            "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
        )  # Allow concurrent runs to have distinct operating-system identities.
        cli_config.register_pipeline_options(parser, validate_cached_rerun_count, validate_max_cached_experiments)

        parsed_args = parser.parse_args()  # Parse CLI arguments before cross-option validation.
        if parsed_args.cache_statistics_only and not parsed_args.dataset_path:
            parser.error("--cache-statistics-only requires an explicit --dataset-path")
        if parsed_args.prune_completed_models and not parsed_args.dataset_path:
            parser.error(
                "--prune-completed-models requires an explicit --dataset-path (one CSV or one combined dataset"
                " directory)"
            )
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
            _exit_if_coordinator_memory_exhaustion()
            print(f"{BackgroundColors.YELLOW}Warning: Failed to load config file {config_path}: {e}{Style.RESET_ALL}")
            return {}  # Return empty dict on error
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        _exit_if_coordinator_memory_exhaustion()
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


def validate_feature_extraction_n_jobs(
    value: Any, source: str = "evaluation.feature_extraction_n_jobs"
) -> int:  # Validate the independent feature extraction thread setting.
    """
    Validate a feature extraction thread setting.

    :param value: Configured feature extraction thread value.
    :param source: User-facing setting name used in validation errors.
    :return: Validated integer value.
    """

    return configuration.validate_worker_count(value, f"{source} must be -1 or an integer greater than 0")


def validate_training_progress_interval_minutes(
    value: Any, source: str = "evaluation.training_progress_interval_minutes"
) -> float:  # Validate the recurring classifier progress interval.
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

    return run_configuration.validate_cached_rerun_count(
        value, source, parse_persisted_experiment_run_value=parse_persisted_experiment_run_value
    )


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

    return run_configuration.resolve_cached_rerun_count(
        config, CONFIG=CONFIG, validate_cached_rerun_count=validate_cached_rerun_count
    )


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

    return run_configuration.parse_persisted_experiment_run_value(
        value, source, validate_experiment_runs=validate_experiment_runs
    )


def get_current_experiment_run(config: Optional[dict] = None) -> int:
    """
    Resolve the current stacking experiment run index.

    :param config: Runtime configuration dictionary.
    :return: Current one-based run index.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    return validate_experiment_runs(
        config.get("stacking", {}).get("experiment_run", 1), "stacking.experiment_run"
    )  # Return validated current run.


def derive_experiment_run_seed(base_seed: Any, experiment_run: int) -> int:
    """
    Derive a deterministic seed for one experiment run.

    :param base_seed: Configured base random seed.
    :param experiment_run: One-based experiment run index.
    :return: Run-specific random seed.
    """

    if isinstance(base_seed, bool) or not isinstance(
        base_seed, int
    ):  # Require the same integer seed shape used by existing configs.
        raise ValueError("random_state must be an integer")  # Reject unsupported seed payloads.
    run_index = validate_experiment_runs(experiment_run, "stacking.experiment_run")  # Validate the one-based run index.
    if run_index == 1:  # Preserve existing run 1 seed behavior exactly.
        return int(base_seed)  # Return the configured base seed unchanged.
    return int((int(base_seed) + run_index - 1) % (2**32 - 1))  # Vary later runs reproducibly.


def build_experiment_run_config(config: dict, experiment_run: int) -> dict:
    """
    Build a runtime configuration for one experiment run.

    :param config: Base runtime configuration dictionary.
    :param experiment_run: One-based experiment run index.
    :return: Isolated runtime configuration for the requested run.
    """

    return run_configuration.build_experiment_run_config(
        config,
        experiment_run,
        derive_experiment_run_seed=derive_experiment_run_seed,
        validate_experiment_runs=validate_experiment_runs,
    )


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


def get_stacking_results_file_path(
    csv_path: str, config: Optional[dict] = None, experiment_run: Optional[int] = None, legacy: bool = False
) -> Path:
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
    run_index = (
        get_current_experiment_run(config)
        if experiment_run is None
        else validate_experiment_runs(experiment_run, "stacking.experiment_run")
    )  # Resolve the active run index.
    results_filename = config.get("stacking", {}).get(
        "results_filename", "Stacking_Classifiers_Results.csv"
    )  # Read the configured final result filename.
    dataset_root = resolve_dataset_root_path(str(csv_path))  # Resolve output root from file or directory input.
    stacking_results_dir = config.get("stacking", {}).get(
        "results_dir", "Stacking"
    )  # Read the configured stacking result directory.
    output_filename = build_experiment_run_filename(
        results_filename, run_index, legacy=legacy
    )  # Build the final result filename for this run.
    return dataset_root / stacking_results_dir / output_filename  # Return the complete final result path.


def migrate_legacy_final_results_file_for_run(csv_path: str, config: Optional[dict] = None) -> None:
    """Copy an unsuffixed final-result CSV into the run 1 filename when needed."""
    return run_storage.migrate_legacy_final_results_file_for_run(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def parse_result_storage_run_index(file_path: str, legacy_path: str) -> int:
    """Parse the run index encoded by one result-storage filename."""
    return run_storage.parse_result_storage_run_index(
        file_path,
        legacy_path,
        _runtime=sys.modules[__name__],
    )


def discover_result_storage_files(legacy_path: str) -> List[Tuple[Path, int, bool]]:
    """Discover legacy and run-specific result-storage CSV files."""
    return run_storage.discover_result_storage_files(
        legacy_path,
        _runtime=sys.modules[__name__],
    )


def strip_cache_artifact_suffix(filename: str) -> str:
    """Strip cache artifact suffixes used by primary, backup, and lock files."""
    return run_storage.strip_cache_artifact_suffix(
        filename,
        _runtime=sys.modules[__name__],
    )


def parse_cache_artifact_run_index(file_path: str, legacy_path: str) -> Optional[int]:
    """Parse the run index encoded by one cache artifact filename."""
    return run_storage.parse_cache_artifact_run_index(
        file_path,
        legacy_path,
        _runtime=sys.modules[__name__],
    )


def discover_cache_artifact_run_numbers(csv_path: str, config: Optional[dict] = None) -> List[int]:
    """Discover cache run numbers from primary, backup, and lock artifacts."""
    return run_storage.discover_cache_artifact_run_numbers(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def resolve_cached_rerun_target_runs(
    csv_paths: List[str],
    requested_count: int,
    config: Optional[dict] = None,
    max_cached_experiments: Optional[int] = None,
) -> List[int]:
    """Resolve target cache run indices for canonical cached experiment coverage."""
    return run_storage.resolve_cached_rerun_target_runs(
        csv_paths,
        requested_count,
        config,
        max_cached_experiments,
        _runtime=sys.modules[__name__],
    )


def emit_cached_rerun_limit_message(current_count: int, max_count: int) -> None:
    """Emit the cached-rerun maximum completion message."""
    return run_storage.emit_cached_rerun_limit_message(
        current_count,
        max_count,
        _runtime=sys.modules[__name__],
    )


def resolve_cached_rerun_runs(csv_path: str, config: Optional[dict] = None) -> Tuple[int, int]:
    """Resolve source and destination run numbers for cache-driven rerun mode."""
    return run_storage.resolve_cached_rerun_runs(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def load_cached_rerun_source_cache(
    csv_path: str,
    config: Optional[dict] = None,
) -> Tuple[dict, List[int]]:
    """Load latest valid cached rows across all discovered source runs."""
    return run_storage.load_cached_rerun_source_cache(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def resolve_cached_rerun_destination_run(csv_path: str, config: Optional[dict] = None) -> int:
    """Resolve the next destination run number for cache-driven rerun mode."""
    return run_storage.resolve_cached_rerun_destination_run(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def resolve_cached_rerun_f1_score(result_entry: dict) -> float:
    """Resolve cached F1 score used for cache-driven rerun ordering."""
    return run_storage.resolve_cached_rerun_f1_score(
        result_entry,
        _runtime=sys.modules[__name__],
    )


def build_cached_rerun_evaluation_plan(
    evaluation_plan: List[Tuple[str, bool, Optional[float], str]],
    source_cache: dict,
    tasks: List[dict],
    attack_types_combined: Any,
    require_all: bool = False,
    ordering_cache: Optional[dict] = None,
    destination_cache: Optional[dict] = None,
) -> Tuple[List[Tuple[str, bool, Optional[float], str]], dict]:
    """Build a rerun plan from cached entries ordered by descending cached F1."""
    return run_storage.build_cached_rerun_evaluation_plan(
        evaluation_plan,
        source_cache,
        tasks,
        attack_types_combined,
        require_all,
        ordering_cache,
        destination_cache,
        _runtime=sys.modules[__name__],
    )


def normalize_experiment_run_column(df: pd.DataFrame, expected_experiment_run: int, source_path: str) -> pd.DataFrame:
    """
    Normalize and validate the experiment_run column for one result file.

    :param df: Result DataFrame loaded from disk.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: DataFrame with a validated experiment_run column.
    """

    return final_file_storage.normalize_experiment_run_column(
        df,
        expected_experiment_run,
        source_path,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        validate_experiment_runs=validate_experiment_runs,
    )


def normalize_stacking_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Migrate legacy stacking metric columns into the canonical schema.

    :param df: Stacking result DataFrame using current or legacy metric names.
    :return: DataFrame containing canonical metrics without obsolete aggregate columns.
    """

    return evaluation_metrics.normalize_stacking_metric_columns(df)


def normalize_final_results_dataframe(
    df: pd.DataFrame, config: Optional[dict], expected_experiment_run: int, source_path: str
) -> pd.DataFrame:
    """
    Normalize one final-result CSV to the current run-aware schema.

    :param df: Final-result DataFrame loaded from disk.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Normalized final-result DataFrame.
    """

    return final_file_storage.normalize_final_results_dataframe(
        df,
        config,
        expected_experiment_run,
        source_path,
        CONFIG=CONFIG,
        build_cache_identity_from_row=build_cache_identity_from_row,
        deduplicate_cache_dataframe=deduplicate_cache_dataframe,
        deserialize_cache_dataframe=deserialize_cache_dataframe,
        get_stacking_results_csv_columns=get_stacking_results_csv_columns,
        normalize_cache_dataframe=normalize_cache_dataframe,
        normalize_experiment_run_column=normalize_experiment_run_column,
        normalize_stacking_metric_columns=normalize_stacking_metric_columns,
        reorder_and_annotate_dataframe=reorder_and_annotate_dataframe,
    )


def read_validated_final_results_file(
    final_path: str, config: Optional[dict] = None, expected_experiment_run: Optional[int] = None
) -> pd.DataFrame:
    """
    Read and validate one final-result CSV file.

    :param final_path: Final-result CSV path.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the filename.
    :return: Normalized final-result DataFrame.
    """

    return final_file_storage.read_validated_final_results_file(
        final_path,
        config,
        expected_experiment_run,
        CONFIG=CONFIG,
        get_current_experiment_run=get_current_experiment_run,
        normalize_final_results_dataframe=normalize_final_results_dataframe,
        validate_experiment_runs=validate_experiment_runs,
    )


def write_final_results_dataframe_temporary(
    final_path: str, result_df: pd.DataFrame, config: Optional[dict], expected_experiment_run: int, purpose: str
) -> str:
    """
    Stage one normalized final-result CSV transaction.

    :param final_path: Destination final-result CSV path.
    :param result_df: Complete final-result snapshot to stage.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the destination filename.
    :param purpose: Short transaction purpose label.
    :return: Validated temporary file path.
    """

    return final_file_storage.write_final_results_dataframe_temporary(
        final_path,
        result_df,
        config,
        expected_experiment_run,
        purpose,
        CONFIG=CONFIG,
        build_cache_identity_from_row=build_cache_identity_from_row,
        normalize_cache_dataframe=normalize_cache_dataframe,
        normalize_final_results_dataframe=normalize_final_results_dataframe,
        read_validated_final_results_file=read_validated_final_results_file,
        remove_cache_temporary_file=remove_cache_temporary_file,
        sync_cache_file_data=sync_cache_file_data,
    )


def persist_final_results_dataframe_atomically(
    final_path: str,
    result_df: pd.DataFrame,
    primary_df: Optional[pd.DataFrame],
    backup_df: Optional[pd.DataFrame],
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
) -> None:
    """Delegate to :func:`cache_storage.persist_final_results_dataframe_atomically` with the active runtime."""
    return cache_storage.persist_final_results_dataframe_atomically(
        final_path,
        result_df,
        primary_df,
        backup_df,
        config,
        expected_experiment_run,
        _runtime=sys.modules[__name__],
    )


def migrate_cache_storage_for_reference(csv_path: str, config: Optional[dict] = None) -> None:
    """Normalize cache CSV files for one dataset reference before planning."""
    return run_storage.migrate_cache_storage_for_reference(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def migrate_final_storage_for_reference(csv_path: str, config: Optional[dict] = None) -> None:
    """Normalize final-result CSV files for one dataset reference before planning."""
    return run_storage.migrate_final_storage_for_reference(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def migrate_result_storage_files_for_reference(csv_path: str, config: Optional[dict] = None) -> None:
    """Normalize cache and final-result CSV files for one dataset reference."""
    return run_storage.migrate_result_storage_files_for_reference(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def migrate_experiment_result_files_for_startup(
    input_path: str,
    files_to_process: List[str],
    execution_mode: str,
    config: Optional[dict] = None,
) -> None:
    """Normalize active experiment result files before scheduling begins."""
    return run_storage.migrate_experiment_result_files_for_startup(
        input_path,
        files_to_process,
        execution_mode,
        config,
        _runtime=sys.modules[__name__],
    )


# Select clean-interpreter feature workers without inheriting initialized native thread pools
FEATURE_PROCESS_START_METHOD = "spawn"
FEATURE_PROCESS_STATUS_FIELDS = (
    "total",
    "cached",
    "pending",
    "running",
    "computed",
    "failed",
    "skipped",
    "completed",
)  # Define synchronized global and feature-local status fields
FEATURE_PROCESS_STATUS_INDEX = {
    name: index for index, name in enumerate(FEATURE_PROCESS_STATUS_FIELDS)
}  # Resolve compact shared-array positions by status name
SKIP_RULE_FEATURE_ALIASES = {
    "Full Features": ("full", "full_features", "full-features", "Full Features"),
    "Explicit Features": ("explicit", "explicit_features", "explicit-features", "Explicit Features"),
    "Extra Trees Features": ("extra_trees", "extratrees", "extra-trees", "Extra Trees", "Extra Trees Features"),
    "GA Features": ("ga", "genetic_algorithm", "genetic-algorithm", "Genetic Algorithm", "GA Features"),
    "PCA Components": ("pca", "pca_components", "pca-components", "PCA Components"),
    "RFE Features": ("rfe", "rfe_features", "rfe-features", "RFE Features"),
}  # Map feature-set aliases to runtime names.
SKIP_RULE_CLASSIFIER_ALIASES = {
    "Random Forest": ("random_forest", "randomforest", "random-forest", "Random Forest"),
    "SVM": ("svm", "support_vector_machine", "support-vector-machine", "Support Vector Machine"),
    "XGBoost": ("xgboost", "xgb", "XGBoost"),
    "Logistic Regression": ("logistic_regression", "logistic-regression", "Logistic Regression"),
    "KNN": ("knn", "k_nearest_neighbors", "k-nearest-neighbors", "K Nearest Neighbors"),
    "Nearest Centroid": ("nearest_centroid", "nearest-centroid", "Nearest Centroid"),
    "Gradient Boosting": ("gradient_boosting", "gradient-boosting", "Gradient Boosting"),
    "LightGBM": ("lightgbm", "lgbm", "LightGBM"),
    "MLP (Neural Net)": ("mlp", "mlp_neural_net", "mlp-neural-net", "neural_net", "Neural Net", "MLP Neural Net"),
    "FT-Transformer": ("ft_transformer", "ft-transformer", "FT Transformer"),
    "Tabular ResNet": ("tabular_resnet", "tabular-resnet", "Tabular ResNet"),
    "ResNet18": ("resnet18", "resnet_18", "resnet-18", "ResNet18"),
    "AutoEncoder": ("autoencoder", "auto_encoder", "auto-encoder", "AutoEncoder"),
    "LSTM": ("lstm", "LSTM"),
    "Extra Trees": ("extra_trees_classifier", "extra_trees", "extra-trees", "Extra Trees"),
    "Decision Tree": ("decision_tree", "decision-tree", "Decision Tree"),
    "StackingClassifier": ("stacking", "stacking_classifier", "stacking-classifier", "StackingClassifier"),
}  # Map classifier aliases to runtime names.
SKIP_RULE_HYPERPARAMETER_ALIASES = {
    "Default Hyperparameters": (
        "default",
        "default_hyperparameters",
        "default-hyperparameters",
        "Default Hyperparameters",
    ),
    "Optimized Hyperparameters": (
        "optimized",
        "optimized_hyperparameters",
        "optimized-hyperparameters",
        "Optimized Hyperparameters",
    ),
}  # Map hyperparameter aliases to runtime labels.


def resolve_skip_combination_rules_source(
    file_config: dict, cli_args: Any
) -> str:  # Resolve skip-rule configuration source.
    """
    Resolve skip-combination precedence source.

    :param file_config: Raw configuration loaded from YAML.
    :param cli_args: Parsed CLI arguments or None.
    :return: Source label for logging.
    """

    return run_configuration.resolve_skip_combination_rules_source(file_config, cli_args)


def resolve_only_combination_rules_source(file_config: dict, cli_args: Any) -> str:
    """
    Resolve only-combination precedence source.

    :param file_config: Raw configuration loaded from YAML.
    :param cli_args: Parsed CLI arguments or None.
    :return: Source label for logging.
    """

    if (
        cli_args is not None and getattr(cli_args, "only_combination", None) is not None
    ):  # Detect explicit repeatable CLI rules.
        return "CLI"  # Report CLI replacement source.
    if isinstance(file_config, dict) and "only_combinations" in file_config.get(
        "stacking", {}
    ):  # Detect YAML-provided allowlist.
        return "YAML"  # Report YAML source.
    return "Default"  # Report internal default source.


def validate_feature_set_workers(
    value: Any, source: str = "evaluation.feature_set_workers"
) -> dict:  # Normalize and validate persistent feature-set process counts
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

    return run_configuration.merge_configs(
        defaults,
        file_config,
        cli_args,
        SKIP_RULE_CLASSIFIER_ALIASES=SKIP_RULE_CLASSIFIER_ALIASES,
        SKIP_RULE_FEATURE_ALIASES=SKIP_RULE_FEATURE_ALIASES,
        SKIP_RULE_HYPERPARAMETER_ALIASES=SKIP_RULE_HYPERPARAMETER_ALIASES,
        apply_automl_only_mode=apply_automl_only_mode,
        apply_stacking_only_mode=apply_stacking_only_mode,
        deep_merge_dicts=deep_merge_dicts,
        resolve_only_combination_rules_source=resolve_only_combination_rules_source,
        resolve_skip_combination_rules_source=resolve_skip_combination_rules_source,
        send_exception_via_telegram=send_exception_via_telegram,
        validate_cached_rerun_count=validate_cached_rerun_count,
        validate_experiment_runs=validate_experiment_runs,
        validate_feature_extraction_n_jobs=validate_feature_extraction_n_jobs,
        validate_feature_set_workers=validate_feature_set_workers,
        validate_training_progress_interval_minutes=validate_training_progress_interval_minutes,
    )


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
        clean = config.get("logging", {}).get("clean", True) and os.environ.get("DDOS_DETECTOR_BOOT_REPLAY") != "1"

        os.makedirs(logs_dir, exist_ok=True)  # Ensure logs directory exists
        log_stem = (
            "automl_only"
            if config.get("stacking", {}).get("automl_only", False)
            else ("stacking_only" if config.get("stacking", {}).get("stacking_only", False) else Path(__file__).stem)
        )  # Isolate each requested mode from concurrent full-pipeline output.
        log_path = Path(logs_dir) / f"{log_stem}.log"  # Build log file path

        logger = Logger(
            str(log_path), clean=clean, timestamp_timezone=SAO_PAULO_TIMEZONE_NAME
        )  # Create one São Paulo timestamped Logger instance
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

    global TELEGRAM_BOT
    previous_bot = TELEGRAM_BOT
    TELEGRAM_BOT = None
    if getattr(telegram_module, "TELEGRAM_BOT", None) is previous_bot:
        telegram_module.TELEGRAM_BOT = None

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        telegram_enabled = config.get("telegram", {}).get("enabled", True)  # Get telegram enabled flag

        if not telegram_enabled:  # If Telegram is disabled
            return  # Skip setup

        verbose_output(
            f"{BackgroundColors.GREEN}Setting up Telegram bot for messages...{Style.RESET_ALL}", config=config
        )  # Output the verbose message

        if config.get("telegram", {}).get("verify_env", True):
            verify_dot_env_file(config)  # Verify the same repository provider used by the client.

        try:  # Try to initialize the Telegram bot
            TELEGRAM_BOT = TelegramBot(
                env_file=notification_context.telegram_env_file(
                    __file__, config.get("telegram", {}).get("verify_env", True)
                )
            )
            telegram_module.TELEGRAM_BOT = TELEGRAM_BOT  # Share the initialized bot with the imported exception sender
            notification_context.publish_device_context(
                telegram_module, __file__, system_name=platform.system, basename=os.path.basename
            )
            telegram_module.EXECUTION_ID = ensure_execution_id(
                config
            )  # Share the stable execution identity with outbound Telegram formatting
            if start_inbound_listener:  # Only the top-level controller should consume Telegram updates
                TELEGRAM_BOT.start_inbound_listener()  # Start non-blocking configured-chat inbound delivery
        except Exception as e:
            print(
                f"{BackgroundColors.RED}Failed to initialize Telegram bot: {e}{Style.RESET_ALL}"
            )  # Report initialization failure to terminal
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

    return worker_admission.set_threads_limit_based_on_ram(
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        TELEGRAM_BOT=TELEGRAM_BOT,
        psutil=psutil,
        send_exception_via_telegram=send_exception_via_telegram,
        send_telegram_message=send_telegram_message,
        verbose_output=verbose_output,
    )


def resolve_feature_extraction_n_jobs(
    config=None,
) -> Tuple[int, int, Optional[str]]:  # Resolve requested and RAM-safe feature extraction thread counts.
    """
    Resolve requested and effective feature extraction thread counts.

    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: Tuple of requested value, effective value, and optional adjustment reason.
    """

    return worker_admission.resolve_feature_extraction_n_jobs(
        config, CONFIG=CONFIG, psutil=psutil, validate_feature_extraction_n_jobs=validate_feature_extraction_n_jobs
    )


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

    return dataset_discovery.get_files_to_process(
        directory_path,
        file_extension,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
        verify_filepath_exists=verify_filepath_exists,
    )


def order_files_by_size_descending(files_list: List[str], config: Optional[dict] = None) -> List[str]:
    """
    Order dataset files by filesystem size descending.

    :param files_list: List of dataset file paths.
    :param config: Configuration dictionary used for verbose output.
    :return: List of dataset file paths ordered by size descending.
    """

    return dataset_discovery.order_files_by_size_descending(
        files_list,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
    )


def get_dataset_name(input_path):
    """
    Extract the dataset name from CSVs path.

    :param input_path: Path to the CSVs files
    :return: Dataset name
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Extracting dataset name from CSV path:"
            f" {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}"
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

    return dataset_discovery.detect_label_column(columns, send_exception_via_telegram=send_exception_via_telegram)


def process_single_file(f, config=None):
    """
    Process a single dataset file: load, preprocess, and extract target and features.

    :param f: Path to the dataset CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (df_clean, target_col, feat_cols) or None if invalid
    """

    return dataset_combination.process_single_file(
        f,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        detect_label_column=detect_label_column,
        load_dataset=load_dataset,
        preprocess_dataframe=preprocess_dataframe,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
        write_memory_phase_event=write_memory_phase_event,
    )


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

    return dataset_combination.handle_target_column_consistency(
        target_col_name,
        this_target,
        f,
        df_clean,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def intersect_features(common_features, feat_cols, config=None):
    """
    Intersect features with common features set.

    :param common_features: Current common features set (or None)
    :param feat_cols: Feature columns in this file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Updated common features set
    """

    return dataset_combination.intersect_features(
        common_features,
        feat_cols,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def find_common_features_and_target(processed_files, config=None):
    """
    Find common features and consistent target column from processed files.

    :param processed_files: List of (f, df_clean, target_col, feat_cols)
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (common_features, target_col_name, dfs) or (None, None, []) if invalid
    """

    return dataset_combination.find_common_features_and_target(
        processed_files,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        handle_target_column_consistency=handle_target_column_consistency,
        intersect_features=intersect_features,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def create_reduced_dataframes(dfs, common_features, target_col_name, config=None):
    """
    Create reduced dataframes with only common features and target.

    :param dfs: List of (f, df_clean)
    :param common_features: List of common feature names
    :param target_col_name: Name of the target column
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of reduced dataframes
    """

    return dataset_combination.create_reduced_dataframes(
        dfs,
        common_features,
        target_col_name,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def combine_and_clean_dataframes(reduced_dfs, config=None):
    """
    Combine reduced dataframes, clean, and validate.

    :param reduced_dfs: List of reduced dataframes
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Combined dataframe or None if empty
    """

    owned_frames = [reduced_dfs]
    del reduced_dfs
    return dataset_combination.combine_and_clean_dataframes(
        owned_frames.pop(),
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def combine_dataset_files(files_list, config=None):
    """
    Load, preprocess and combine multiple dataset CSVs into a single DataFrame.

    :param files_list: List of dataset CSV file paths to combine
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Combined DataFrame with aligned features and target, or None if no compatible files found
    """

    return dataset_combination.combine_dataset_files(
        files_list,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        combine_and_clean_dataframes=combine_and_clean_dataframes,
        create_reduced_dataframes=create_reduced_dataframes,
        find_common_features_and_target=find_common_features_and_target,
        process_single_file=process_single_file,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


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
    Align each processed file to the common feature set, assign attack type labels, concatenate into a single DataFrame,
    and clean infinite/NaN values.

    :param processed_files_with_labels: List of tuples (file_path, df_clean, target_col, feat_cols, attack_label).
    :param common_features_list: Sorted list of feature column names shared across all files.
    :param attack_types_set: Set of unique attack type strings used to build the final sorted list.
    :param config: Configuration dictionary passed through for verbose output.
    :return: Tuple of (combined_df, attack_types_list) on success, or None when the result is empty after cleaning.
    """

    return dataset_combination.concat_files_into_combined_files_df(
        processed_files_with_labels,
        common_features_list,
        attack_types_set,
        config,
        BackgroundColors=BackgroundColors,
        LSTM_ROW_ORDER_COLUMN=LSTM_ROW_ORDER_COLUMN,
        LSTM_SOURCE_FILE_COLUMN=LSTM_SOURCE_FILE_COLUMN,
        verbose_output=verbose_output,
        write_memory_phase_event=write_memory_phase_event,
    )


def compute_common_features_across_files(processed_files_with_labels, config):
    """
    Compute the intersection of feature columns across all processed files and determine the common target column name.

    :param processed_files_with_labels: List of tuples (file_path, df_clean, target_col, feat_cols, attack_label).
    :param config: Configuration dictionary passed through for verbose output.
    :return: Tuple of (common_features_list, target_col_name) on success, or None when no common features exist.
    """

    return dataset_combination.compute_common_features_across_files(
        processed_files_with_labels, config, BackgroundColors=BackgroundColors, verbose_output=verbose_output
    )


def process_files_and_extract_labels(files_list, config):
    """
    Process each dataset file, extract its attack type label, and accumulate results into a list suitable for combined
    files evaluation.

    :param files_list: List of dataset CSV file paths to process.
    :param config: Configuration dictionary passed through to processing helpers.
    :return: Tuple of (processed_files_with_labels, attack_types_set) on success, or None when no files could be
        processed.
    """

    return dataset_combination.process_files_and_extract_labels(
        files_list,
        config,
        BackgroundColors=BackgroundColors,
        extract_attack_label_from_path=extract_attack_label_from_path,
        process_single_file=process_single_file,
        verbose_output=verbose_output,
    )


def combine_files_for_combined_evaluation(files_list, config=None):
    """
    Combine multiple dataset files into a single combined files evaluation dataset.
    Each file represents a different attack type and becomes a unique class label.

    :param files_list: List of dataset CSV file paths to combine for combined files evaluation
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (combined_df, attack_types_list, target_col_name) or (None, None, None) if failed
    """

    return dataset_combination.combine_files_for_combined_evaluation(
        files_list,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        compute_common_features_across_files=compute_common_features_across_files,
        concat_files_into_combined_files_df=concat_files_into_combined_files_df,
        process_files_and_extract_labels=process_files_and_extract_labels,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def find_data_augmentation_file(original_file_path, config=None):
    """
    Find the corresponding data augmentation artifact for an original dataset file.
    Matches configured naming: <parent>/Data_Augmentation/Samples/<stem><augmentation suffix><format extension>.

    :param original_file_path: Path to the original CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Path to the augmented file if it exists, None otherwise
    """

    return synthetic_inputs.find_data_augmentation_file(
        original_file_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        resolve_format_extension=resolve_format_extension,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def load_augmented_files_for_combined_evaluation(original_files_list, config=None):
    """
    Load augmented data files corresponding to original files for combined files evaluation mode.

    :param original_files_list: List of original dataset CSV file paths
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of augmented file paths (None entries where augmented file not found)
    """

    return synthetic_inputs.load_augmented_files_for_combined_evaluation(
        original_files_list,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        find_data_augmentation_file=find_data_augmentation_file,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def merge_original_and_augmented(original_df, augmented_df, config=None):
    """
    Merge original and augmented dataframes by concatenating them.

    :param original_df: Original DataFrame
    :param augmented_df: Augmented DataFrame
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Merged DataFrame
    """

    return synthetic_inputs.merge_original_and_augmented(
        original_df,
        augmented_df,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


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

    return figure_export.ensure_figure_min_4k_and_save(plt, fig, path, dpi, **kwargs)


def plot_per_class_metric(metric_dict: dict, metric_name: str, output_path: str, dpi: int, fmt: str) -> None:
    """Delegate to :func:`reporting_pipeline.plot_per_class_metric` with the active runtime."""
    return reporting_pipeline.plot_per_class_metric(
        metric_dict,
        metric_name,
        output_path,
        dpi,
        fmt,
        _runtime=sys.modules[__name__],
    )


def plot_global_metrics(global_metrics: dict, output_path: str, dpi: int, fmt: str) -> None:
    """Delegate to :func:`reporting_pipeline.plot_global_metrics` with the active runtime."""
    return reporting_pipeline.plot_global_metrics(
        global_metrics,
        output_path,
        dpi,
        fmt,
        _runtime=sys.modules[__name__],
    )


def generate_and_save_metric_plots(y_true, y_pred, stacking_config: dict, resolved_results_dir: str) -> None:
    """Delegate to :func:`reporting_pipeline.generate_and_save_metric_plots` with the active runtime."""
    return reporting_pipeline.generate_and_save_metric_plots(
        y_true,
        y_pred,
        stacking_config,
        resolved_results_dir,
        _runtime=sys.modules[__name__],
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
        path_is_directory = resolve_path_represents_directory(
            str(file_path)
        )  # Resolve whether experiment identity comes from a directory.
        file_stem = (
            build_filename_safe_dataset_identity(resolve_canonical_dataset_identity(str(file_path), True))
            if path_is_directory
            else Path(file_path).stem
        )  # Resolve experiment filename identity by path scope.
        ratio_tag = (
            f"_ratio{int(augmentation_ratio * 100)}" if augmentation_ratio is not None else ""
        )  # Build ratio tag string or empty
        experiment_id = (  # Concatenate all parts into unique identifier
            f"{timestamp}_{file_stem}_{experiment_mode}{ratio_tag}"
        )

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

    return synthetic_inputs.validate_augmented_dataframe(
        original_df,
        augmented_df,
        file_path,
        BackgroundColors=BackgroundColors,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def sample_augmented_by_ratio(augmented_df, original_df, ratio, config=None):
    """
    Samples rows from the augmented DataFrame proportional to the original dataset size.

    :param augmented_df: Full augmented DataFrame to sample from
    :param original_df: Original DataFrame used to determine sample count
    :param ratio: Float ratio (e.g., 0.25 means 25% of original size)
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Sampled DataFrame with at most ratio * len(original_df) rows, or None on failure
    """

    return synthetic_inputs.sample_augmented_by_ratio(
        augmented_df,
        original_df,
        ratio,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def encode_known_synthetic_labels(labels: Any, class_labels: Any) -> np.ndarray:
    """Encode synthetic labels in original-training class order and mark classes absent from training.

    :param labels: Raw synthetic label values aligned with candidate rows.
    :param class_labels: Original-training LabelEncoder classes in encoded order.
    :return: Encoded synthetic labels, with -1 for labels absent from the original training classes.
    """

    return augmentation_selection.encode_known_synthetic_labels(labels, class_labels, np=np, pd=pd)


def allocate_synthetic_class_quotas(
    original_counts: Dict[int, int], available_counts: Dict[int, int], ratio: float
) -> Tuple[Dict[int, int], Fraction]:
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


def report_synthetic_class_allocation(
    original_counts: Dict[int, int],
    available_counts: Dict[int, int],
    quotas: Dict[int, int],
    ratio: float,
    effective_ratio: Fraction,
    class_labels: Optional[Any] = None,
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

    synthetic_inputs.report_synthetic_class_allocation(
        original_counts,
        available_counts,
        quotas,
        ratio,
        effective_ratio,
        class_labels,
        BackgroundColors=BackgroundColors,
    )


def select_synthetic_training_samples(
    augmented_df: pd.DataFrame,
    original_train_labels: np.ndarray,
    label_encoder: LabelEncoder,
    ratio: float,
    config: Optional[dict] = None,
) -> pd.DataFrame:
    """Select deterministic synthetic training rows independently for every original training class.

    :param augmented_df: Cleaned synthetic samples with the positional target column.
    :param original_train_labels: Encoded labels from the fixed original training partition.
    :param label_encoder: Encoder fitted only on original training labels.
    :param ratio: Requested synthetic-to-original-training ratio per class.
    :param config: Runtime configuration dictionary.
    :return: Selected synthetic rows in deterministic class and sample order.
    """

    return synthetic_inputs.select_synthetic_training_samples(
        augmented_df,
        original_train_labels,
        label_encoder,
        ratio,
        config,
        CONFIG=CONFIG,
        encode_known_synthetic_labels=encode_known_synthetic_labels,
        select_synthetic_training_indices=select_synthetic_training_indices,
    )


def select_synthetic_training_indices(
    synthetic_labels: Any,
    original_train_labels: Any,
    ratio: float,
    config: Optional[dict] = None,
    class_labels: Optional[Any] = None,
) -> np.ndarray:
    """Select deterministic synthetic row positions that preserve the original training class proportions.

    :param synthetic_labels: Encoded synthetic labels aligned with candidate rows, with -1 for unusable classes.
    :param original_train_labels: Encoded labels from the fixed original training partition.
    :param ratio: Requested synthetic-to-original-training ratio per class.
    :param config: Runtime configuration dictionary.
    :param class_labels: Optional original labels in encoded order for allocation reports.
    :return: Ordered synthetic row positions selected without replacement.
    """

    return synthetic_inputs.select_synthetic_training_indices(
        synthetic_labels,
        original_train_labels,
        ratio,
        config,
        class_labels,
        CONFIG=CONFIG,
        allocate_synthetic_class_quotas=allocate_synthetic_class_quotas,
        report_synthetic_class_allocation=report_synthetic_class_allocation,
    )


def sample_combined_files_by_ratio(
    files_list, original_sample_count, ratio, config=None, return_provenance=False, full_population=False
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

    return synthetic_inputs.sample_combined_files_by_ratio(
        files_list,
        original_sample_count,
        ratio,
        config,
        return_provenance,
        full_population,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        process_single_file=process_single_file,
        verbose_output=verbose_output,
    )


def build_tsne_output_directory(original_file_path, augmented_file_path):
    """
    Build output directory path for t-SNE plots preserving nested dataset structure.

    :param original_file_path: Path to original dataset file
    :param augmented_file_path: Path to augmented dataset file
    :return: Path object for t-SNE output directory
    """

    return feature_visualization.build_tsne_output_directory(
        original_file_path,
        augmented_file_path,
        BackgroundColors=BackgroundColors,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def combine_and_label_augmentation_data(original_df, augmented_df=None, label_col=None):
    """
    Combine original and augmented data with source labels for t-SNE visualization.

    :param original_df: DataFrame with original data
    :param augmented_df: DataFrame with augmented data (None for original-only)
    :param label_col: Name of the label/class column
    :return: Combined DataFrame with composite labels for visualization
    """

    return feature_visualization.combine_and_label_augmentation_data(
        original_df,
        augmented_df,
        label_col,
        BackgroundColors=BackgroundColors,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def prepare_numeric_features_for_tsne(df, exclude_col='tsne_label'):
    """
    Extract and prepare numeric features from DataFrame for t-SNE.

    :param df: DataFrame with mixed features
    :param exclude_col: Column name to exclude from numeric extraction
    :return: Tuple (numeric_array, labels_array, success_flag)
    """

    return feature_visualization.prepare_numeric_features_for_tsne(
        df,
        exclude_col,
        BackgroundColors=BackgroundColors,
        StandardScaler=StandardScaler,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def compute_and_save_tsne_plot(X_scaled, labels, output_path, title, perplexity=30, random_state=42):
    """Delegate to :func:`reporting_pipeline.compute_and_save_tsne_plot` with the active runtime."""
    return reporting_pipeline.compute_and_save_tsne_plot(
        X_scaled,
        labels,
        output_path,
        title,
        perplexity,
        random_state,
        _runtime=sys.modules[__name__],
    )


def generate_augmentation_tsne_visualization(
    original_file, original_df, augmented_df=None, augmentation_ratio=None, experiment_mode="original_only", config=None
):
    """Delegate to :func:`reporting_pipeline.generate_augmentation_tsne_visualization` with the active runtime."""
    return reporting_pipeline.generate_augmentation_tsne_visualization(
        original_file,
        original_df,
        augmented_df,
        augmentation_ratio,
        experiment_mode,
        config,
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
    except Exception:  # If styling fails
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
        return dataframe_reporting.render_frame(
            df, csv_path, apply_zebra_style, export_dataframe_image, beside_csv=True
        )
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
            df,
            is_visualizable,
            lambda: generate_table_image_from_dataframe(df, csv_path),
            lambda error: print(
                f"{BackgroundColors.YELLOW}Warning: PNG generation failed for {Path(csv_path).name}:"
                f" {error}{Style.RESET_ALL}"
            ),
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

    return feature_visualization.aggregate_feature_usage(results_df, top_n, CONFIG=CONFIG)


def export_top_features_csv(feature_counts_df, csv_path, dataset_file=None):
    """
    Export aggregated top-N feature counts to CSV.

    :param feature_counts_df: DataFrame produced by aggregate_feature_usage()
    :param csv_path: Destination CSV path
    :return: Path to saved CSV file
    """

    return feature_visualization.export_top_features_csv(
        feature_counts_df,
        csv_path,
        dataset_file,
        CONFIG=CONFIG,
        get_stacking_output_dir=get_stacking_output_dir,
        validate_output_path=validate_output_path,
    )


def generate_feature_usage_heatmap(feature_counts_df, output_path, dataset_file=None):
    """
    Generate and save a heatmap PNG from feature counts DataFrame.

    :param feature_counts_df: DataFrame indexed by feature with per-model columns and a `total` column
    :param output_path: Destination PNG path
    :return: Path to saved PNG file
    """

    return feature_visualization.generate_feature_usage_heatmap(
        feature_counts_df,
        output_path,
        dataset_file,
        CONFIG=CONFIG,
        ensure_figure_min_4k_and_save=ensure_figure_min_4k_and_save,
        get_stacking_output_dir=get_stacking_output_dir,
        validate_output_path=validate_output_path,
    )


def save_augmentation_comparison_results(file_path, comparison_results, config=None):
    """Delegate to :func:`reporting_pipeline.save_augmentation_comparison_results` with the active runtime."""
    return reporting_pipeline.save_augmentation_comparison_results(
        file_path,
        comparison_results,
        config,
        _runtime=sys.modules[__name__],
    )


def find_local_feature_file(file_dir, filename, config=None):
    """Delegate to :func:`feature_artifact_loading.find_local_feature_file` using the active domain dependencies."""
    return feature_artifact_loading.find_local_feature_file(
        file_dir,
        filename,
        config,
        _runtime=sys.modules[__name__],
    )


def find_parent_feature_file(file_dir, filename, config=None):
    """Delegate to :func:`feature_artifact_loading.find_parent_feature_file` using the active domain dependencies."""
    return feature_artifact_loading.find_parent_feature_file(
        file_dir,
        filename,
        config,
        _runtime=sys.modules[__name__],
    )


def find_dataset_level_feature_file(file_path, filename, config=None):
    """
    Delegate to :func:`feature_artifact_loading.find_dataset_level_feature_file` using the active domain dependencies.
    """
    return feature_artifact_loading.find_dataset_level_feature_file(
        file_path,
        filename,
        config,
        _runtime=sys.modules[__name__],
    )


def find_feature_file(file_path, filename, config=None):
    """Delegate to :func:`feature_artifact_loading.find_feature_file` using the active domain dependencies."""
    return feature_artifact_loading.find_feature_file(
        file_path,
        filename,
        config,
        _runtime=sys.modules[__name__],
    )


def extract_genetic_algorithm_features(file_path, config=None):
    """
    Delegate to :func:`feature_artifact_loading.extract_genetic_algorithm_features` using the active domain
    dependencies.
    """
    return feature_artifact_loading.extract_genetic_algorithm_features(
        file_path,
        config,
        _runtime=sys.modules[__name__],
    )


def extract_principal_component_analysis_features(file_path, config=None):
    """
    Delegate to :func:`feature_artifact_loading.extract_principal_component_analysis_features` using the active domain
    dependencies.
    """
    return feature_artifact_loading.extract_principal_component_analysis_features(
        file_path,
        config,
        _runtime=sys.modules[__name__],
    )


def extract_recursive_feature_elimination_features(file_path, config=None):
    """
    Delegate to :func:`feature_artifact_loading.extract_recursive_feature_elimination_features` using the active domain
    dependencies.
    """
    return feature_artifact_loading.extract_recursive_feature_elimination_features(
        file_path,
        config,
        _runtime=sys.modules[__name__],
    )


def extract_extra_trees_features(file_path: str, config: Optional[dict] = None) -> Optional[List[str]]:
    """
    Delegate to :func:`feature_artifact_loading.extract_extra_trees_features` using the active domain dependencies.
    """
    return feature_artifact_loading.extract_extra_trees_features(
        file_path,
        config,
        _runtime=sys.modules[__name__],
    )


def load_feature_selection_results(file_path, config=None):
    """
    Delegate to :func:`feature_artifact_loading.load_feature_selection_results` using the active domain dependencies.
    """
    return feature_artifact_loading.load_feature_selection_results(
        file_path,
        config,
        _runtime=sys.modules[__name__],
    )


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

    return input_formats.load_arff_with_scipy(
        input_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def load_arff_with_liac(input_path: str, config=None) -> pd.DataFrame:
    """
    Load an ARFF file using the liac-arff library.

    :param input_path: Path to the ARFF file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the ARFF file.
    """

    return input_formats.load_arff_with_liac(
        input_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def load_arff_file(input_path: str, config=None) -> pd.DataFrame:
    """
    Load an ARFF file, trying scipy first and falling back to liac-arff if needed.

    :param input_path: Path to the ARFF file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the ARFF file.
    """

    return input_formats.load_arff_file(
        input_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        load_arff_with_liac=load_arff_with_liac,
        load_arff_with_scipy=load_arff_with_scipy,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def load_parquet_file(input_path: str, config=None) -> pd.DataFrame:
    """
    Load a Parquet file into a pandas DataFrame.

    :param input_path: Path to the Parquet file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the Parquet file.
    """

    return input_formats.load_parquet_file(
        input_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def load_txt_file(input_path: str, config=None) -> pd.DataFrame:
    """
    Load a TXT file into a pandas DataFrame, assuming tab-separated values.

    :param input_path: Path to the TXT file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame containing the loaded dataset.
    """

    return input_formats.load_txt_file(
        input_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def dispatch_format_loader(file_path: str, file_format: str, config=None) -> pd.DataFrame:
    """
    Dispatch dataset loading to the appropriate loader based on the given file format.

    :param file_path: Path to the dataset file to load.
    :param file_format: File format string: arff, csv, parquet, or txt.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the file.
    """

    return input_formats.dispatch_format_loader(
        file_path,
        file_format,
        config,
        CONFIG=CONFIG,
        load_arff_file=load_arff_file,
        load_parquet_file=load_parquet_file,
        load_txt_file=load_txt_file,
        send_exception_via_telegram=send_exception_via_telegram,
    )


def load_augmented_dataset(file_path: str, config=None) -> Optional[pd.DataFrame]:
    """
    Load an augmented dataset file and return a DataFrame.
    Supports csv, txt, parquet, and arff formats via stacking.augmentation_file_format.

    :param file_path: Path to the augmented dataset file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: DataFrame or None if file not found or invalid.
    """

    return input_formats.load_augmented_dataset(
        file_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        dispatch_format_loader=dispatch_format_loader,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
        verify_filepath_exists=verify_filepath_exists,
    )


def load_dataset(file_path: str, config=None) -> Optional[pd.DataFrame]:
    """
    Load a dataset file and return a DataFrame.
    Supports csv, txt, parquet, and arff formats via stacking.dataset_file_format.

    :param file_path: Path to the dataset file.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: DataFrame
    """

    return input_formats.load_dataset(
        file_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        dispatch_format_loader=dispatch_format_loader,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
        verify_filepath_exists=verify_filepath_exists,
    )


def sanitize_feature_name(name: str) -> str:
    """
    Normalize a single feature name for whitespace-agnostic, case-insensitive comparison only.

    :param name: Raw feature name string to normalize for comparison.
    :return: Normalized lowercase feature name string suitable for comparison only.
    """

    return feature_matrix_preparation.sanitize_feature_name(
        name, send_exception_via_telegram=send_exception_via_telegram
    )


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
        _owned_df,
        remove_zero_variance,
        config,
        _runtime=sys.modules[__name__],
    )


def scale_and_split(X, y, test_size=0.2, random_state=42, config=None, row_metadata: Optional[pd.DataFrame] = None):
    """Delegate to :func:`preprocessing_pipeline.scale_and_split` with the active runtime."""
    _owned_X = [X]
    del X
    return preprocessing_pipeline.scale_and_split(
        _owned_X,
        y,
        test_size,
        random_state,
        config,
        row_metadata,
        _runtime=sys.modules[__name__],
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

        classifiers_list = config.get("stacking", {}).get(
            "enabled_classifiers", None
        )  # Read optional classifier filter list from config

        if classifiers_list is None:  # If no classifier filter key is present, preserve original behavior
            return {
                name: model
                for name, model in models.items()
                if name not in ("FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM")
            }  # Preserve the original nine-classifier default without enabling expensive neural models

        unique_classifiers = list(
            dict.fromkeys(classifiers_list)
        )  # Deduplicate classifiers list while preserving insertion order
        filtered_models = {
            k: v for k, v in models.items() if k in unique_classifiers
        }  # Retain only classifiers whose names appear in the filter list

        # Return filtered models dictionary, may be empty if all names were invalid or list was empty
        return filtered_models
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

    return classifier_hyperparameters.filter_matching_hyperparams(
        df,
        csv_path,
        config,
        entrypoint_path=__file__,
        resolve_dataset_root_path=resolve_dataset_root_path,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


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

    return classifier_hyperparameters.extract_hyperparameter_optimization_results(
        csv_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        filter_matching_hyperparams=filter_matching_hyperparams,
        selected_row_runtime_seconds=selected_row_runtime_seconds,
        send_exception_via_telegram=send_exception_via_telegram,
        store_runtime_phase_value=store_runtime_phase_value,
        verbose_output=verbose_output,
    )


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

    return classifier_hyperparameters.apply_hyperparameters_to_models(
        hyperparams_map,
        models_map,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        normalize=normalize,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def resolve_hyperparameters_for_model(model_name: str, hyperparams_map: dict) -> Optional[dict]:
    """
    Resolve optimized parameters for one classifier.

    :param model_name: Configured classifier name.
    :param hyperparams_map: Mapping of artifact classifier names to parameter dictionaries.
    :return: Parameter dictionary for the classifier, or None when unavailable.
    """

    return classifier_hyperparameters.resolve_hyperparameters_for_model(
        model_name, hyperparams_map, normalize=normalize
    )


def build_optimized_hyperparameter_models(file_path: str, config: Optional[dict]) -> Tuple[dict, dict]:
    """
    Build optimized models for classifiers with valid artifacts.

    :param file_path: Dataset file path used to locate the hyperparameter artifact.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Tuple of optimized model mapping and applied parameter mapping.
    """

    return classifier_hyperparameters.build_optimized_hyperparameter_models(
        file_path,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        derive_experiment_run_seed=derive_experiment_run_seed,
        extract_hyperparameter_optimization_results=extract_hyperparameter_optimization_results,
        get_current_experiment_run=get_current_experiment_run,
        get_models=get_models,
        normalize=normalize,
        resolve_hyperparameters_for_model=resolve_hyperparameters_for_model,
    )


def hpo_compatible_pca(n_components, config=None):
    if (config or {}).get("stacking", {}).get("hpo_context"):
        return PCA(n_components=n_components, svd_solver="full", random_state=42)
    return PCA(n_components=n_components)


def build_stacking_pca_cache_context(
    file_path: str,
    source_files: List[str],
    feature_names: List[Any],
    X_train_scaled: Any,
    X_test_scaled: Any,
    scaler: Any,
    n_components: int,
    evaluation_identity: dict,
    config: Optional[dict] = None,
) -> dict:  # Build deterministic provenance for one fitted stacking PCA transformer.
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

    return pca_artifact_validation.build_stacking_pca_cache_context(
        file_path,
        source_files,
        feature_names,
        X_train_scaled,
        X_test_scaled,
        scaler,
        n_components,
        evaluation_identity,
        config,
        PCA=PCA,
        hpo_compatible_pca=hpo_compatible_pca,
        normalize_metadata_for_json=normalize_metadata_for_json,
    )


def resolve_stacking_pca_artifact_paths(
    file_path: str, cache_context: dict, config: dict
) -> dict:  # Resolve dataset-local fitted PCA artifact paths using the stacking model convention.
    """
    Resolve dataset-local fitted PCA artifact paths using the stacking model convention.

    :param file_path: Dataset file or directory identity used by stacking.
    :param cache_context: Deterministic PCA compatibility context.
    :param config: Runtime configuration dictionary.
    :return: Dictionary containing stacking, model, metadata, transformer, and legacy paths.
    """

    return pca_artifact_validation.resolve_stacking_pca_artifact_paths(
        file_path,
        cache_context,
        config,
        build_filename_safe_dataset_identity=build_filename_safe_dataset_identity,
        get_stacking_output_dir=get_stacking_output_dir,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_dataset_root_path=resolve_dataset_root_path,
        validate_output_path=validate_output_path,
    )


def calculate_file_sha256(file_path: str) -> str:  # Calculate a streaming SHA-256 digest for one artifact file.
    """
    Calculate a streaming SHA-256 digest for one artifact file.

    :param file_path: Artifact file path to digest.
    :return: Lowercase SHA-256 hexadecimal digest.
    """

    digest = hashlib.sha256()  # Initialize the artifact integrity digest.
    with open(file_path, "rb") as file_obj:  # Open the artifact for bounded streaming reads.
        return sha256_stream(file_obj, digest=digest)


def write_stacking_pca_artifact_atomically(
    value: Any, destination_path: str, artifact_format: str
) -> None:  # Write one PCA cache artifact through a same-directory atomic replacement.
    """
    Write one PCA cache artifact through a same-directory atomic replacement.

    :param value: Python object or metadata dictionary to persist.
    :param destination_path: Final artifact path.
    :param artifact_format: Serialization format, either joblib or json.
    :return: None.
    """

    pca_artifact_validation.write_stacking_pca_artifact_atomically(value, destination_path, artifact_format, dump=dump)


def acquire_stacking_artifact_lock(lock_path: str, exclusive: bool) -> Any:
    """
    Acquire a process-safe lock for one dataset's stacking model artifacts.

    :param lock_path: Dataset-local lock file path.
    :param exclusive: Whether the caller will write or delete artifacts.
    :return: Open lock file that releases the lock when closed.
    """

    return pca_artifact_validation.acquire_stacking_artifact_lock(lock_path, exclusive)


def validate_stacking_pca_cache_metadata(
    metadata: Any, expected_context: dict, artifact_paths: dict
) -> Optional[str]:  # Validate provenance metadata before any transformer deserialization.
    """
    Validate provenance metadata before any transformer deserialization.

    :param metadata: Parsed PCA cache metadata payload.
    :param expected_context: Current deterministic PCA compatibility context.
    :param artifact_paths: Current expected artifact paths and cache identity.
    :return: Rejection reason string, or None when metadata is compatible.
    """

    return pca_artifact_validation.validate_stacking_pca_cache_metadata(metadata, expected_context, artifact_paths)


def validate_loaded_stacking_pca_transformer(
    transformer: Any, expected_context: dict, metadata: dict
) -> Optional[str]:  # Validate the deserialized fitted PCA object against current provenance.
    """
    Validate the deserialized fitted PCA object against current provenance.

    :param transformer: Deserialized fitted PCA object.
    :param expected_context: Current deterministic PCA compatibility context.
    :param metadata: Validated cache metadata payload.
    :return: Rejection reason string, or None when the transformer is compatible.
    """

    return pca_artifact_validation.validate_loaded_stacking_pca_transformer(
        transformer, expected_context, metadata, PCA=PCA, normalize_metadata_for_json=normalize_metadata_for_json
    )


def load_stacking_pca_cache(
    expected_context: dict, artifact_paths: dict, config: Optional[dict] = None
) -> Optional[PCA]:  # Load a fitted PCA transformer only after strict metadata and integrity validation.
    """Delegate to :func:`model_artifacts.load_stacking_pca_cache` with the active runtime."""
    return model_artifacts.load_stacking_pca_cache(
        expected_context,
        artifact_paths,
        config,
        _runtime=sys.modules[__name__],
    )


def save_stacking_pca_cache(
    transformer: PCA, cache_context: dict, artifact_paths: dict, config: Optional[dict] = None
) -> bool:  # Atomically save a fitted PCA transformer and companion provenance metadata.
    """Delegate to :func:`model_artifacts.save_stacking_pca_cache` with the active runtime."""
    return model_artifacts.save_stacking_pca_cache(
        transformer,
        cache_context,
        artifact_paths,
        config,
        _runtime=sys.modules[__name__],
    )


def apply_pca_transformation(
    X_train_scaled,
    X_test_scaled,
    pca_n_components,
    file_path=None,
    config=None,
    feature_names=None,
    scaler=None,
    source_files=None,
    cache_context=None,
    fit_row_count=None,
):  # Apply or safely reuse the fitted PCA transformation for one evaluation split.
    """Delegate to :func:`preprocessing_pipeline.apply_pca_transformation` with the active runtime."""
    return preprocessing_pipeline.apply_pca_transformation(
        X_train_scaled,
        X_test_scaled,
        pca_n_components,
        file_path,
        config,
        feature_names,
        scaler,
        source_files,
        cache_context,
        fit_row_count,
        _runtime=sys.modules[__name__],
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
        metadata[f"{prefix}_nbytes_gb"] = round(arr.nbytes / (1024**3), 4)  # Store byte count in GiB
        metadata[f"{prefix}_c_contiguous"] = bool(arr.flags.c_contiguous)  # Store C-contiguous flag
        metadata[f"{prefix}_f_contiguous"] = bool(arr.flags.f_contiguous)  # Store F-contiguous flag
        metadata[f"{prefix}_writeable"] = bool(arr.flags.writeable)  # Store writeability flag
        metadata[f"{prefix}_base_type"] = (
            type(arr.base).__name__ if arr.base is not None else None
        )  # Store base owner type when present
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
        _exit_if_coordinator_memory_exhaustion()
        return 0  # Treat unknown objects as zero-byte for spill threshold decisions


def resolve_feature_source_spill_base_directory(file: str, config: Optional[dict] = None) -> Path:
    """
    Delegate to :func:`memory_lifecycle.resolve_feature_source_spill_base_directory` using the active domain
    dependencies.
    """
    return memory_lifecycle.resolve_feature_source_spill_base_directory(
        file,
        config,
        _runtime=sys.modules[__name__],
    )


def cleanup_stale_feature_source_directories(base_directory: Path, config: Optional[dict] = None) -> None:
    """
    Delegate to :func:`memory_lifecycle.cleanup_stale_feature_source_directories` using the active domain dependencies.
    """
    return memory_lifecycle.cleanup_stale_feature_source_directories(
        base_directory,
        config,
        _runtime=sys.modules[__name__],
    )


def close_feature_source_memmap(array: Any, array_name: str) -> None:
    """Delegate to :func:`memory_lifecycle.close_feature_source_memmap` using the active domain dependencies."""
    return memory_lifecycle.close_feature_source_memmap(
        array,
        array_name,
        _runtime=sys.modules[__name__],
    )


def spill_array_to_memmap(array: Any, temp_dir: str, name: str) -> Tuple[np.memmap, str]:
    """Delegate to :func:`memory_lifecycle.spill_array_to_memmap` using the active domain dependencies."""
    return memory_lifecycle.spill_array_to_memmap(
        array,
        temp_dir,
        name,
        _runtime=sys.modules[__name__],
    )


def cleanup_feature_source_arrays(feature_source_arrays: Optional[dict], config: Optional[dict] = None) -> None:
    """Delegate to :func:`memory_lifecycle.cleanup_feature_source_arrays` using the active domain dependencies."""
    return memory_lifecycle.cleanup_feature_source_arrays(
        feature_source_arrays,
        config,
        _runtime=sys.modules[__name__],
    )


def maybe_spill_feature_source_arrays(feature_source_arrays: dict, file: str, config: Optional[dict] = None) -> None:
    """Delegate to :func:`memory_lifecycle.maybe_spill_feature_source_arrays` using the active domain dependencies."""
    return memory_lifecycle.maybe_spill_feature_source_arrays(
        feature_source_arrays,
        file,
        config,
        _runtime=sys.modules[__name__],
    )


def cleanup_tracked_feature_source_directories(config: Optional[dict] = None) -> None:
    """
    Delegate to :func:`memory_lifecycle.cleanup_tracked_feature_source_directories` using the active domain
    dependencies.
    """
    return memory_lifecycle.cleanup_tracked_feature_source_directories(
        config,
        _runtime=sys.modules[__name__],
    )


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


def build_stacking_model_artifact_context(
    dataset_csv_path: str,
    source_files: List[str],
    execution_mode_str: str,
    attack_types_combined: Any,
    target_column: str,
    model_name: str,
    model: Any,
    feature_set: str,
    input_feature_names: List[Any],
    model_feature_names: List[Any],
    label_classes: List[Any],
    transformer: Any,
    hyperparameters_enabled: bool,
    experiment_run: int = 1,
    random_state: int = 42,
) -> dict:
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

    return model_artifact_identity.build_stacking_model_artifact_context(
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
        StandardScaler=StandardScaler,
        assert_predictive_feature_schema=assert_predictive_feature_schema,
        artifact_context=artifact_context,
        normalize_metadata_for_json=normalize_metadata_for_json,
        validate_experiment_runs=validate_experiment_runs,
    )


def resolve_stacking_model_artifact_paths(
    dataset_name: str, dataset_csv_path: str, model_name: str, feature_set: str, artifact_context: dict, config: dict
) -> dict:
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

    return model_artifact_identity.resolve_stacking_model_artifact_paths(
        dataset_name,
        dataset_csv_path,
        model_name,
        feature_set,
        artifact_context,
        config,
        get_stacking_output_dir=get_stacking_output_dir,
        validate_output_path=validate_output_path,
    )


def stacking_model_artifact_pair_is_valid(artifact_paths: dict, artifact_context: dict) -> bool:
    """
    Verify that one classifier model and metadata pair is complete and synchronized.

    :param artifact_paths: Resolved classifier artifact paths.
    :param artifact_context: Expected deterministic compatibility context.
    :return: True when the existing pair can be retained without rewriting.
    """

    return model_artifact_identity.stacking_model_artifact_pair_is_valid(
        artifact_paths, artifact_context, calculate_file_sha256=calculate_file_sha256
    )


def cleanup_superseded_stacking_model_artifacts(
    artifact_paths: dict, artifact_context: dict, config: Optional[dict] = None
) -> None:
    """
    Remove temporary classifier files for the exact current artifact identity.

    :param artifact_paths: Resolved current classifier artifact paths.
    :param artifact_context: Current deterministic compatibility context.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    model_artifact_identity.cleanup_superseded_stacking_model_artifacts(
        artifact_paths, artifact_context, config, BackgroundColors=BackgroundColors
    )


def cleanup_incomplete_stacking_model_transactions(models_directory: str, config: Optional[dict] = None) -> None:
    """Delegate to :func:`model_artifacts.cleanup_incomplete_stacking_model_transactions` with the active runtime."""
    return model_artifacts.cleanup_incomplete_stacking_model_transactions(
        models_directory,
        config,
        _runtime=sys.modules[__name__],
    )


def should_export_completed_classifier(
    config: dict, result_entry: dict, confusion_matrix_prefix: Optional[str], *, requires_model_artifact: bool = False
) -> bool:
    """Call only after the existing primary/backup cache persistence succeeds.

    On missing scientific evidence, retain the model for recovery. Never remove
    an existing shared artifact here: another run may have loaded it already.
    """
    return model_artifact_identity.should_export_completed_classifier(
        config,
        result_entry,
        confusion_matrix_prefix,
        requires_model_artifact=requires_model_artifact,
        format_historical_model_recovery_identity=format_historical_model_recovery_identity,
        normalize_artifact_identity_value=normalize_artifact_identity_value,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def export_model_and_scaler(
    model,
    scaler,
    dataset_name,
    model_name,
    feature_set=None,
    dataset_csv_path=None,
    config=None,
    artifact_context=None,
    label_encoder=None,
    transformer=None,
    force_replace_incompatible=False,
):
    """Delegate to :func:`model_artifacts.export_model_and_scaler` with the active runtime."""
    return model_artifacts.export_model_and_scaler(
        model,
        scaler,
        dataset_name,
        model_name,
        feature_set,
        dataset_csv_path,
        config,
        artifact_context,
        label_encoder,
        transformer,
        force_replace_incompatible,
        _runtime=sys.modules[__name__],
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


def load_existing_model_if_available(
    model_name, dataset_file, dataset_name, feature_set, artifact_context, config=None
):
    """Delegate to :func:`model_artifacts.load_existing_model_if_available` with the active runtime."""
    return model_artifacts.load_existing_model_if_available(
        model_name,
        dataset_file,
        dataset_name,
        feature_set,
        artifact_context,
        config,
        _runtime=sys.modules[__name__],
    )


def evaluate_individual_classifier(
    model,
    model_name,
    X_train,
    y_train,
    X_test,
    y_test,
    dataset_file=None,
    scaler=None,
    feature_names=None,
    feature_set=None,
    config=None,
    phase_metadata=None,
    training_ram_stats=None,
    fit_model=True,
    notification_context=None,
    hyperparameters_enabled: Optional[bool] = None,
    augmentation_ratio: Optional[float] = None,
    precomputed_predictions: Optional[np.ndarray] = None,
    precomputed_prediction_seconds: float = 0.0,
    training_eta_callback: Optional[Callable[[str, Optional[float]], None]] = None,
    estimated_training_seconds: Optional[float] = None,
    cancellation_checker: Optional[Callable[[], bool]] = None,
    local_combination_index: Optional[int] = None,
    local_combination_total: Optional[int] = None,
    active_workers_callback: Optional[Callable[[], str]] = None,
    previous_run_duration_label: str = "unavailable",
    eta_pending_run_experiments_label: str = "unavailable",
    class_labels: Optional[Any] = None,
    # Evaluate one classifier with watcher metadata, RAM statistics, optional bounded predictions, and cooperative
    # cancellation
):
    """Delegate to :func:`individual_evaluation.evaluate_individual_classifier` using the active domain dependencies."""
    _owned_model = [model]
    del model
    return individual_evaluation.evaluate_individual_classifier(
        _owned_model,
        model_name,
        X_train,
        y_train,
        X_test,
        y_test,
        dataset_file,
        scaler,
        feature_names,
        feature_set,
        config,
        phase_metadata,
        training_ram_stats,
        fit_model,
        notification_context,
        hyperparameters_enabled,
        augmentation_ratio,
        precomputed_predictions,
        precomputed_prediction_seconds,
        training_eta_callback,
        estimated_training_seconds,
        cancellation_checker,
        local_combination_index,
        local_combination_total,
        active_workers_callback,
        previous_run_duration_label,
        eta_pending_run_experiments_label,
        class_labels,
        _runtime=sys.modules[__name__],
    )


def evaluate_stacking_classifier(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    config=None,
    training_ram_stats=None,
    fit_model=True,
    notification_context=None,
    feature_set=None,
    hyperparameters_enabled: Optional[bool] = None,
    augmentation_ratio: Optional[float] = None,
    training_eta_callback: Optional[Callable[[str, Optional[float]], None]] = None,
    local_combination_index: Optional[int] = None,
    local_combination_total: Optional[int] = None,
    previous_run_duration_label: str = "unavailable",
    eta_pending_run_experiments_label: str = "unavailable",
    class_labels: Optional[Any] = None,
    estimated_training_seconds: Optional[float] = None,
):  # Evaluate stacking with RAM statistics and notification context
    """Delegate to :func:`classifier_execution.evaluate_stacking_classifier` with the active runtime."""
    return classifier_execution.evaluate_stacking_classifier(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        config,
        training_ram_stats,
        fit_model,
        notification_context,
        feature_set,
        hyperparameters_enabled,
        augmentation_ratio,
        training_eta_callback,
        local_combination_index,
        local_combination_total,
        previous_run_duration_label,
        eta_pending_run_experiments_label,
        class_labels,
        estimated_training_seconds,
        _runtime=sys.modules[__name__],
    )


def save_shap_summary_and_bar_plots(
    shap_values_summary,
    X_test_sampled,
    feature_names,
    output_dir,
    dataset_name,
    model_name,
    max_display,
    feature_set=None,
    explainer_name=None,
    shape_metadata=None,
    model_class_count=None,
    config=None,
):
    """Delegate to :func:`explainability_pipeline.save_shap_summary_and_bar_plots` with the active runtime."""
    return explainability_pipeline.save_shap_summary_and_bar_plots(
        shap_values_summary,
        X_test_sampled,
        feature_names,
        output_dir,
        dataset_name,
        model_name,
        max_display,
        feature_set,
        explainer_name,
        shape_metadata,
        model_class_count,
        config,
        _runtime=sys.modules[__name__],
    )


def generate_shap_explanations(
    model,
    X_test,
    y_test,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    execution_mode,
    config=None,
    feature_set=None,
):
    """Delegate to :func:`explainability_pipeline.generate_shap_explanations` with the active runtime."""
    return explainability_pipeline.generate_shap_explanations(
        model,
        X_test,
        y_test,
        feature_names,
        output_dir,
        model_name,
        dataset_name,
        execution_mode,
        config,
        feature_set,
        _runtime=sys.modules[__name__],
    )


def generate_lime_explanations(
    model, X_test, y_test, feature_names, output_dir, model_name, dataset_name, execution_mode, config=None
):
    """Delegate to :func:`explainability_pipeline.generate_lime_explanations` with the active runtime."""
    return explainability_pipeline.generate_lime_explanations(
        model,
        X_test,
        y_test,
        feature_names,
        output_dir,
        model_name,
        dataset_name,
        execution_mode,
        config,
        _runtime=sys.modules[__name__],
    )


def generate_permutation_importance(
    model, X_test, y_test, feature_names, output_dir, model_name, dataset_name, config=None
):
    """Delegate to :func:`explainability_pipeline.generate_permutation_importance` with the active runtime."""
    return explainability_pipeline.generate_permutation_importance(
        model,
        X_test,
        y_test,
        feature_names,
        output_dir,
        model_name,
        dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def extract_linear_model_importance(model, feature_names, output_dir, model_name, dataset_name, config=None):
    """Delegate to :func:`explainability_pipeline.extract_linear_model_importance` with the active runtime."""
    return explainability_pipeline.extract_linear_model_importance(
        model,
        feature_names,
        output_dir,
        model_name,
        dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def extract_tree_based_importance(model, feature_names, output_dir, model_name, dataset_name, config=None):
    """Delegate to :func:`explainability_pipeline.extract_tree_based_importance` with the active runtime."""
    return explainability_pipeline.extract_tree_based_importance(
        model,
        feature_names,
        output_dir,
        model_name,
        dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def extract_model_feature_importance(model, feature_names, output_dir, model_name, dataset_name, config=None):
    """Delegate to :func:`explainability_pipeline.extract_model_feature_importance` with the active runtime."""
    return explainability_pipeline.extract_model_feature_importance(
        model,
        feature_names,
        output_dir,
        model_name,
        dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def generate_combined_importance_report(
    shap_result,
    lime_result,
    perm_result,
    model_result,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    config=None,
):
    """Delegate to :func:`explainability_pipeline.generate_combined_importance_report` with the active runtime."""
    return explainability_pipeline.generate_combined_importance_report(
        shap_result,
        lime_result,
        perm_result,
        model_result,
        feature_names,
        output_dir,
        model_name,
        dataset_name,
        config,
        _runtime=sys.modules[__name__],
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
                    remaining = parts[idx + 1 : -1]  # Exclude filename from remaining segments.
                else:
                    remaining = parts[idx + 1 :]  # Include all trailing directory parts when no file present.
                if remaining:  # If there are trailing segments, append them with underscores.
                    label = base + "_" + "_".join([seg for seg in remaining])  # Build final label by joining segments.
        else:
            label = p.stem  # Single-file mode: use filename stem as label.
        return label  # Return assembled label.
    except Exception:
        return Path(input_path).stem  # Fallback to stem on unexpected errors.


def run_explainability_pipeline(
    model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config=None
):
    """Delegate to :func:`explainability_pipeline.run_explainability_pipeline` with the active runtime."""
    return explainability_pipeline.run_explainability_pipeline(
        model,
        model_name,
        X_test,
        y_test,
        feature_names,
        dataset_file,
        feature_set,
        execution_mode,
        config,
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


def snapshot_explainability_inputs(
    model: Any, X_test: Any, y_test: Any, feature_names: Any, config: dict
) -> Tuple[Any, Any, Any, List[Any], dict]:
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
    feature_names_snapshot = (
        list(feature_names) if feature_names is not None else []
    )  # Snapshot feature metadata as an independent list.
    config_snapshot = pickle.loads(
        pickle.dumps(config)
    )  # Snapshot configuration so later mutations do not affect queued work.
    return (
        model_snapshot,
        X_test_snapshot,
        y_test_snapshot,
        feature_names_snapshot,
        config_snapshot,
    )  # Return the detached explainability inputs.


def execute_explainability_job(
    model: Any,
    model_name: str,
    X_test: Any,
    y_test: Any,
    feature_names: List[Any],
    dataset_file: str,
    feature_set: str,
    execution_mode: str,
    config: dict,
) -> Optional[dict]:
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
        return run_explainability_pipeline(
            model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config
        )  # Run the existing explainability pipeline.
    except Exception as e:  # Log explainability failure before propagating it.
        print(str(e))  # Print the error through the existing logging path.
        verbose_output(
            f"{BackgroundColors.YELLOW}Explainability failed for {model_name}: {e}{Style.RESET_ALL}", config=config
        )  # Log failure using the existing verbose pattern.
        send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send failure details through the existing Telegram exception path.
        raise  # Preserve explainability failure propagation.


def prepare_explainability_child_config(config: dict) -> dict:
    """
    Prepare a process-safe configuration snapshot for explainability.

    :param config: Configuration dictionary used by explainability routines.
    :return: Detached configuration dictionary for a child process.
    """

    config_snapshot = pickle.loads(pickle.dumps(config))  # Detach configuration before it crosses the process boundary.
    config_snapshot.setdefault("logging", {})[
        "clean"
    ] = False  # Prevent child logger initialization from truncating the parent log.
    return config_snapshot  # Return child-safe configuration snapshot.


def run_explainability_process(
    status_queue: Any,
    model: Any,
    model_name: str,
    X_test: Any,
    y_test: Any,
    feature_names: List[Any],
    dataset_file: str,
    feature_set: str,
    execution_mode: str,
    config: dict,
    runtime_process_name: Optional[str] = None,
) -> None:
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
    retention_lock = None
    try:  # Initialize child-side runtime state before reporting startup.
        retention_lock = acquire_model_retention_session_lock(exclusive=False)
        if (
            runtime_process_name is not None
        ):  # Re-apply parent-selected runtime title inside spawned explainability children.
            set_runtime_process_name(
                runtime_process_name
            )  # Prevent spawn import fallback names from leaking into htop.
        CONFIG = config  # Set child CONFIG so existing fallback logic remains valid.
        if logger is None:  # Initialize child logging only when the child has no logger.
            initialize_logger(config=config)  # Attach child stdout and stderr to the existing log file in append mode.
        setup_telegram_bot(config=config)  # Initialize Telegram in the child when configured.
        status_queue.put(
            {"status": "started", "pid": os.getpid(), "model_name": model_name, "feature_set": feature_set}
        )  # Confirm successful child startup before heavy explainability begins.
        result = execute_explainability_job(
            model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config
        )  # Run the existing explainability pipeline without reimplementation.
        result_keys = (
            sorted(result.keys()) if isinstance(result, dict) else []
        )  # Summarize result shape without sending large artifacts through the queue.
        status_queue.put(
            {
                "status": "success",
                "pid": os.getpid(),
                "model_name": model_name,
                "feature_set": feature_set,
                "result_keys": result_keys,
            }
        )  # Report successful explainability completion.
    except BaseException as e:  # Report any child failure before preserving the nonzero exit.
        status_queue.put(
            {
                "status": "failure",
                "pid": os.getpid(),
                "model_name": model_name,
                "feature_set": feature_set,
                "exception_type": type(e).__name__,
                "message": str(e),
                "traceback": traceback.format_exc(),
            }
        )  # Send structured child failure details to the parent.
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
        process_record,
        timeout_seconds,
        config,
        _runtime=sys.modules[__name__],
    )


def finalize_explainability_process_record(process_record: dict, config: Optional[dict], terminate: bool) -> None:
    """Delegate to :func:`explainability_pipeline.finalize_explainability_process_record` with the active runtime."""
    return explainability_pipeline.finalize_explainability_process_record(
        process_record,
        config,
        terminate,
        _runtime=sys.modules[__name__],
    )


def reap_finished_explainability_processes(config: Optional[dict] = None) -> None:
    """Delegate to :func:`explainability_pipeline.reap_finished_explainability_processes` with the active runtime."""
    return explainability_pipeline.reap_finished_explainability_processes(
        config,
        _runtime=sys.modules[__name__],
    )


def start_explainability_process(
    model: Any,
    model_name: str,
    X_test: Any,
    y_test: Any,
    feature_names: Any,
    dataset_file: str,
    feature_set: str,
    execution_mode: str,
    config: dict,
) -> dict:
    """Delegate to :func:`explainability_pipeline.start_explainability_process` with the active runtime."""
    return explainability_pipeline.start_explainability_process(
        model,
        model_name,
        X_test,
        y_test,
        feature_names,
        dataset_file,
        feature_set,
        execution_mode,
        config,
        _runtime=sys.modules[__name__],
    )


def schedule_explainability_job(
    model: Any,
    model_name: str,
    X_test: Any,
    y_test: Any,
    feature_names: Any,
    dataset_file: str,
    feature_set: str,
    execution_mode: str,
    config: Optional[dict],
    experiment_mode: str,
    hyperparameters_enabled: bool,
    training_ram_stats: Optional[dict] = None,
) -> Optional[dict]:
    """Delegate to :func:`explainability_pipeline.schedule_explainability_job` with the active runtime."""
    return explainability_pipeline.schedule_explainability_job(
        model,
        model_name,
        X_test,
        y_test,
        feature_names,
        dataset_file,
        feature_set,
        execution_mode,
        config,
        experiment_mode,
        hyperparameters_enabled,
        training_ram_stats,
        _runtime=sys.modules[__name__],
    )


def finalize_pending_explainability_jobs(config: Optional[dict] = None, terminate: bool = False) -> None:
    """Delegate to :func:`explainability_pipeline.finalize_pending_explainability_jobs` with the active runtime."""
    return explainability_pipeline.finalize_pending_explainability_jobs(
        config,
        terminate,
        _runtime=sys.modules[__name__],
    )


def get_hardware_specifications():
    """
    Returns system specs: real CPU model (Windows/Linux/macOS), physical cores,
    RAM in GB, and OS name/version.

    :return: Dictionary with keys: cpu_model, cores, ram_gb, os
    """

    try:
        verbose_output(f"{BackgroundColors.GREEN}Fetching system specifications...{Style.RESET_ALL}")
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
        if column_name not in df.columns:
            df[column_name] = run_metadata.current_hardware(get_hardware_specifications)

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
    config.setdefault("stacking", {}).setdefault(section_name, {})[
        str(key)
    ] = runtime_seconds  # Store current context timing under the caller key.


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
    value = (
        config.get("stacking", {}).get(section_name, {}).get(str(key), None)
    )  # Read stored runtime value for this key.
    return coerce_runtime_seconds(value)  # Return normalized runtime seconds.


def feature_set_runtime_key(feature_set_name: str) -> str:
    """
    Resolve the normalized feature-set runtime key.

    :param feature_set_name: Human-readable feature-set name.
    :return: Stable runtime key.
    """

    return experiment_timings.feature_set_runtime_key(feature_set_name)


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

    store_runtime_phase_value(
        config, "feature_selection_runtime_s_by_feature_set", feature_set_runtime_key(feature_set_name), value
    )  # Store feature-selection timing for current dataset context.


def read_feature_selection_runtime(config: Optional[dict], feature_set_name: str) -> Optional[float]:
    """
    Read feature-selection runtime for one feature set.

    :param config: Runtime configuration dictionary.
    :param feature_set_name: Human-readable feature-set name.
    :return: Runtime seconds, zero for Full Features, or None when unavailable.
    """

    if feature_set_runtime_key(feature_set_name) == "full":  # Full features require no feature-selection artifact.
        return 0.0  # Return exact zero for full-feature mode.
    return read_runtime_phase_value(
        config, "feature_selection_runtime_s_by_feature_set", feature_set_runtime_key(feature_set_name)
    )  # Read selected artifact timing.


def read_hyperparameter_runtime(
    config: Optional[dict], model_name: str, hyperparameters_enabled: bool, feature_set_name: Optional[str] = None
) -> Optional[float]:
    """
    Read hyperparameter optimization runtime for one classifier.

    :param config: Runtime configuration dictionary.
    :param model_name: Classifier model name.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :return: Runtime seconds, zero for default mode, or None when unavailable.
    """

    return experiment_timings.read_hyperparameter_runtime(
        config,
        model_name,
        hyperparameters_enabled,
        feature_set_name,
        CONFIG=CONFIG,
        coerce_runtime_seconds=coerce_runtime_seconds,
        normalize=normalize,
    )


def read_preprocessing_runtime(config: Optional[dict], preprocessing_time_s: Optional[float]) -> Optional[float]:
    """
    Resolve preprocessing runtime for one result row.

    :param config: Runtime configuration dictionary.
    :param preprocessing_time_s: Measured preprocessing seconds for this evaluation context.
    :return: Runtime seconds, or None when unavailable.
    """

    return coerce_runtime_seconds(preprocessing_time_s)  # Return only the measured current preprocessing boundary.


def build_runtime_phase_fields(
    config: Optional[dict],
    feature_set_name: str,
    model_name: str,
    hyperparameters_enabled: bool,
    preprocessing_time_s: Optional[float],
    training_ram_stats: Optional[dict],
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

    return experiment_timings.build_runtime_phase_fields(
        config,
        feature_set_name,
        model_name,
        hyperparameters_enabled,
        preprocessing_time_s,
        training_ram_stats,
        CONFIG=CONFIG,
        coerce_runtime_seconds=coerce_runtime_seconds,
        read_feature_selection_runtime=read_feature_selection_runtime,
        read_hyperparameter_runtime=read_hyperparameter_runtime,
        read_preprocessing_runtime=read_preprocessing_runtime,
    )


def export_feature_artifacts(df, file_path_obj, stacking_dir, config=None):
    """
    Aggregates feature usage statistics, exports the top-features CSV, and generates the heatmap PNG.

    :param df: DataFrame containing stacking results with feature columns
    :param file_path_obj: Path object for the original CSV file used to derive base filenames
    :param stacking_dir: Path object for the Stacking output directory where artifacts are saved
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    return experiment_timings.export_feature_artifacts(
        df,
        file_path_obj,
        stacking_dir,
        config,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        aggregate_feature_usage=aggregate_feature_usage,
        build_filename_safe_dataset_identity=build_filename_safe_dataset_identity,
        export_top_features_csv=export_top_features_csv,
        generate_feature_usage_heatmap=generate_feature_usage_heatmap,
        get_current_experiment_run=get_current_experiment_run,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_path_represents_directory=resolve_path_represents_directory,
        send_exception_via_telegram=send_exception_via_telegram,
    )


def get_stacking_results_csv_columns(config: Optional[dict] = None) -> List[str]:
    """
    Resolve the configured final stacking results column order.

    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Ordered list of final stacking results column names.
    """

    return result_metadata.get_stacking_results_csv_columns(
        config, CONFIG=CONFIG, get_default_stacking_config=get_default_stacking_config
    )


def get_cache_results_csv_columns(config: Optional[dict] = None) -> List[str]:
    """
    Resolve the configured temporary cache results column order.

    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Ordered list of temporary cache results column names.
    """

    return result_metadata.get_cache_results_csv_columns(
        config, CONFIG=CONFIG, get_default_stacking_config=get_default_stacking_config
    )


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

    return result_metadata.result_file_schema_is_current(file_path, expected_columns, allow_additional_columns)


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

    return result_metadata.normalize_metadata_for_json(
        value, depth, normalize_metadata_for_json=normalize_metadata_for_json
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


def serialize_result_hyperparameters(
    model_name: str, hyperparams_map: Optional[dict] = None, effective_hyperparameters: Any = None
) -> Optional[str]:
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

    return result_metadata.resolve_persisted_augmentation_ratio(
        experiment_mode, augmentation_ratio, has_serialized_value=has_serialized_value
    )


def resolve_persisted_feature_selection_enabled(feature_set: Any, feature_selection_enabled: Any) -> bool:
    """
    Resolve row-level feature-selection metadata.

    :param feature_set: Effective feature-set label for the evaluated row.
    :param feature_selection_enabled: Raw feature-selection flag from caller or cache.
    :return: False for Full Features rows, otherwise the normalized caller flag.
    """

    if str(feature_set or "").strip().lower() == "full features":  # Detect the all-feature baseline mode.
        return False  # Full Features does not apply a selection strategy.

    return resolve_boolean_value(
        feature_selection_enabled, False
    )  # Preserve normalized caller semantics for non-baseline feature sets.


def resolve_persisted_data_augmentation_enabled(
    experiment_mode: Any, augmentation_ratio: Any, data_augmentation_enabled: Any
) -> bool:
    """
    Resolve row-level data-augmentation metadata.

    :param experiment_mode: Experiment mode metadata for the row.
    :param augmentation_ratio: Augmentation ratio metadata for the row.
    :param data_augmentation_enabled: Raw data-augmentation flag from caller or cache.
    :return: Boolean indicating whether generated data was used for the row.
    """

    return result_metadata.resolve_persisted_data_augmentation_enabled(
        experiment_mode,
        augmentation_ratio,
        data_augmentation_enabled,
        has_serialized_value=has_serialized_value,
        resolve_boolean_value=resolve_boolean_value,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
    )


def reorder_and_annotate_dataframe(df, config=None):
    """
    Reorders DataFrame columns according to configuration and appends the hardware column.

    :param df: DataFrame containing stacking results to reorder
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Reordered DataFrame with hardware column appended at the proper position
    """

    return result_metadata.reorder_and_annotate_dataframe(
        df,
        config,
        CONFIG=CONFIG,
        add_hardware_column=add_hardware_column,
        get_stacking_results_csv_columns=get_stacking_results_csv_columns,
        send_exception_via_telegram=send_exception_via_telegram,
    )


def flatten_and_serialize_results(results_list):
    """
    Flattens result dictionaries, truncates numeric metrics, and JSON-serializes nested fields.

    :param results_list: List of result dictionaries from classifier evaluation
    :return: List of flattened and serialized row dictionaries ready for DataFrame construction
    """

    return result_metadata.flatten_and_serialize_results(
        results_list,
        has_serialized_value=has_serialized_value,
        normalize_metadata_for_json=normalize_metadata_for_json,
        normalize_result_feature_metadata=normalize_result_feature_metadata,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        resolve_boolean_value=resolve_boolean_value,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_persisted_feature_selection_enabled=resolve_persisted_feature_selection_enabled,
        send_exception_via_telegram=send_exception_via_telegram,
    )


def save_stacking_results(csv_path, results_list, config=None):
    """Delegate to :func:`reporting_pipeline.save_stacking_results` with the active runtime."""
    return reporting_pipeline.save_stacking_results(
        csv_path,
        results_list,
        config,
        _runtime=sys.modules[__name__],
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
            f"{BackgroundColors.GREEN}Generating cache file path for:"
            f" {BackgroundColors.CYAN}{csv_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        run_index = (
            get_current_experiment_run(config)
            if experiment_run is None
            else validate_experiment_runs(experiment_run, "stacking.experiment_run")
        )  # Resolve the active run index.
        cache_prefix = config.get("stacking", {}).get("cache_prefix", "CACHE_")  # Get cache prefix from config
        cache_results_subdir = config.get("stacking", {}).get(
            "cache_results_subdir", "Cache_Results"
        )  # Get cache results subdirectory from config
        path_is_directory = resolve_path_represents_directory(
            str(csv_path)
        )  # Resolve whether cache identity comes from a directory.
        if path_is_directory:  # Use directory identity for combined-files cache names.
            dataset_identity = resolve_canonical_dataset_identity(
                str(csv_path), True
            )  # Resolve canonical directory identity.
            dataset_name = build_filename_safe_dataset_identity(
                dataset_identity
            )  # Build filename-safe directory identity.
            cache_filename_prefix = (  # Use hyphen delimiter for path-derived cache identity.
                f"{cache_prefix.rstrip('_-')}-"
            )
        else:  # Preserve single-file cache naming behavior.
            dataset_name = os.path.splitext(os.path.basename(csv_path))[0]  # Get base dataset name.
            cache_filename_prefix = cache_prefix  # Preserve configured single-file cache prefix.
        stacking_output_dir = get_stacking_output_dir(
            csv_path, config
        )  # Get stacking results directory from config-aware path resolver
        output_dir = os.path.join(
            stacking_output_dir, cache_results_subdir
        )  # Build cache directory inside the stacking results directory

        validate_output_path(
            stacking_output_dir, str(Path(output_dir).resolve())
        )  # Verify cache directory is within the stacking results directory to prevent directory traversal
        os.makedirs(output_dir, exist_ok=True)  # Ensure the cache directory exists
        cache_filename = build_experiment_run_filename(
            f"{cache_filename_prefix}{dataset_name}-Stacking_Classifiers_Results.csv", run_index, legacy=legacy
        )  # Build run-specific cache filename.
        cache_path = os.path.join(output_dir, cache_filename)  # Full cache file path

        return cache_path  # Return the cache file path
    except Exception as e:  # Catch any unexpected exceptions during cache path generation
        print(str(e))  # Log the error message for debugging
        send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send the exception details via Telegram for monitoring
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
            _exit_if_coordinator_memory_exhaustion()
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
        cache_path,
        _runtime=sys.modules[__name__],
    )


@contextmanager  # Provide deterministic lock release for every cache operation.
def cache_file_lock(cache_path: str, exclusive: bool = True) -> Any:
    """Delegate to :func:`cache_storage.cache_file_lock` with the active runtime."""
    yield from cache_storage.cache_file_lock(
        cache_path,
        exclusive,
        _runtime=sys.modules[__name__],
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


def read_validated_cache_file(
    cache_path: str, config: Optional[dict] = None, expected_experiment_run: Optional[int] = None
) -> Tuple[pd.DataFrame, dict]:
    """Delegate to :func:`cache_storage.read_validated_cache_file` with the active runtime."""
    return cache_storage.read_validated_cache_file(
        cache_path,
        config,
        expected_experiment_run,
        _runtime=sys.modules[__name__],
    )


def merge_valid_cache_snapshots(
    primary_df: Optional[pd.DataFrame],
    backup_df: Optional[pd.DataFrame],
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
    source_path: str = "cache snapshots",
) -> Tuple[pd.DataFrame, dict]:
    """Delegate to :func:`cache_storage.merge_valid_cache_snapshots` with the active runtime."""
    return cache_storage.merge_valid_cache_snapshots(
        primary_df,
        backup_df,
        config,
        expected_experiment_run,
        source_path,
        _runtime=sys.modules[__name__],
    )


def migrate_legacy_cache_file_for_run(csv_path: str, config: Optional[dict] = None) -> None:
    """Delegate to :func:`cache_storage.migrate_legacy_cache_file_for_run` with the active runtime."""
    return cache_storage.migrate_legacy_cache_file_for_run(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def load_cache_results(
    csv_path, config=None, notify_discovery: bool = True
):  # Load cache rows with optional operator discovery notification.
    """Delegate to :func:`cache_storage.load_cache_results` with the active runtime."""
    return cache_storage.load_cache_results(
        csv_path,
        config,
        notify_discovery,
        _runtime=sys.modules[__name__],
    )


def remove_cache_file(csv_path, config=None):
    """Delegate to :func:`cache_storage.remove_cache_file` with the active runtime."""
    return cache_storage.remove_cache_file(
        csv_path,
        config,
        _runtime=sys.modules[__name__],
    )


def build_resume_cache_key(
    execution_mode_str: str,
    data_source_label: str,
    experiment_mode: str,
    augmentation_ratio,
    attack_types_combined,
    feature_set: str,
    model_name: str,
    hyperparameters_enabled: bool = False,
) -> tuple:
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

    # Build a deterministic cache key tuple from all relevant dimensions, using JSON serialization for complex fields to
    # ensure hashability and uniqueness
    return cache_identity.build_resume_cache_key(
        execution_mode_str,
        data_source_label,
        experiment_mode,
        augmentation_ratio,
        attack_types_combined,
        feature_set,
        model_name,
        hyperparameters_enabled,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        send_exception_via_telegram=send_exception_via_telegram,
    )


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

    return cache_identity.build_cached_rerun_identity_from_row(row)


def find_cached_rerun_result(task: dict, cache_dict: Optional[dict]) -> Optional[dict]:
    """
    Find persisted rerun row matching one generated task.

    :param task: Generated evaluation task.
    :param cache_dict: Persisted cached rerun rows.
    :return: Matching persisted rerun row, or None.
    """

    return cache_identity.find_cached_rerun_result(
        task,
        cache_dict,
        resolve_boolean_value=resolve_boolean_value,
        resolve_hyperparameter_mode_from_row=resolve_hyperparameter_mode_from_row,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
    )


def normalize_cache_dataframe(
    df: pd.DataFrame,
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
    source_path: str = "cache dataframe",
) -> pd.DataFrame:
    """
    Normalize cache rows from current and legacy temporary cache schemas.

    :param df: Cache DataFrame to normalize.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Cache DataFrame using the canonical temporary cache schema.
    """

    return cache_identity.normalize_cache_dataframe(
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


def prepare_cache_dataframe(
    df: pd.DataFrame,
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
    source_path: str = "cache dataframe",
) -> pd.DataFrame:
    """
    Normalize, deduplicate, and order temporary cache rows.

    :param df: Cache DataFrame to prepare for reading or writing.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Prepared cache DataFrame using the canonical schema.
    """

    return cache_identity.prepare_cache_dataframe(
        df,
        config,
        expected_experiment_run,
        source_path,
        deduplicate_cache_dataframe=deduplicate_cache_dataframe,
        get_cache_results_csv_columns=get_cache_results_csv_columns,
        normalize_cache_dataframe=normalize_cache_dataframe,
    )


def validate_cache_result_payload(
    result_entry: dict, config: Optional[dict] = None
) -> None:  # Validate one cache row before any disk write.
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
        cache_file,
        _runtime=sys.modules[__name__],
    )


def sync_cache_parent_directory(
    cache_path: str,
) -> None:  # Synchronize rename metadata where the platform supports directory descriptors.
    """Delegate to :func:`cache_storage.sync_cache_parent_directory` with the active runtime."""
    return cache_storage.sync_cache_parent_directory(
        cache_path,
        _runtime=sys.modules[__name__],
    )


def remove_cache_temporary_file(temporary_path: Optional[str]) -> None:
    """Delegate to :func:`cache_storage.remove_cache_temporary_file` with the active runtime."""
    return cache_storage.remove_cache_temporary_file(
        temporary_path,
        _runtime=sys.modules[__name__],
    )


def write_cache_dataframe_temporary(
    cache_path: str,
    cache_df: pd.DataFrame,
    config: Optional[dict],
    purpose: str,
    expected_experiment_run: Optional[int] = None,
) -> str:
    """Delegate to :func:`cache_storage.write_cache_dataframe_temporary` with the active runtime."""
    return cache_storage.write_cache_dataframe_temporary(
        cache_path,
        cache_df,
        config,
        purpose,
        expected_experiment_run,
        _runtime=sys.modules[__name__],
    )


def replace_cache_file_atomically(temporary_path: str, destination_path: str) -> None:
    """Delegate to :func:`cache_storage.replace_cache_file_atomically` with the active runtime."""
    return cache_storage.replace_cache_file_atomically(
        temporary_path,
        destination_path,
        _runtime=sys.modules[__name__],
    )


def persist_cache_dataframe_atomically(
    cache_path: str,
    cache_df: pd.DataFrame,
    primary_df: Optional[pd.DataFrame],
    backup_df: Optional[pd.DataFrame],
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
) -> None:
    """Delegate to :func:`cache_storage.persist_cache_dataframe_atomically` with the active runtime."""
    return cache_storage.persist_cache_dataframe_atomically(
        cache_path,
        cache_df,
        primary_df,
        backup_df,
        config,
        expected_experiment_run,
        _runtime=sys.modules[__name__],
    )


def verify_cache_result_persisted(
    cache_ref_file: str, resume_key: tuple, config: Optional[dict] = None
) -> None:  # Verify the real resume loader can discover the written identity.
    """Delegate to :func:`cache_storage.verify_cache_result_persisted` with the active runtime."""
    return cache_storage.verify_cache_result_persisted(
        cache_ref_file,
        resume_key,
        config,
        _runtime=sys.modules[__name__],
    )


def persist_cache_result_entry(
    cache_ref_file: Optional[str], result_entry: dict, cache_dict: Optional[dict], config: Optional[dict] = None
) -> None:
    """Delegate to :func:`cache_storage.persist_cache_result_entry` with the active runtime."""
    return cache_storage.persist_cache_result_entry(
        cache_ref_file,
        result_entry,
        cache_dict,
        config,
        _runtime=sys.modules[__name__],
    )


def persist_exported_model_filename(
    cache_ref_file: Optional[str],
    result_entry: dict,
    cache_dict: Optional[dict],
    exported_model_path: str,
    config: Optional[dict] = None,
) -> str:
    """Delegate to :func:`cache_storage.persist_exported_model_filename` with the active runtime."""
    return cache_storage.persist_exported_model_filename(
        cache_ref_file,
        result_entry,
        cache_dict,
        exported_model_path,
        config,
        _runtime=sys.modules[__name__],
    )


def save_cache_result_entry(csv_path: str, result_entry: dict, config=None) -> None:
    """Delegate to :func:`cache_storage.save_cache_result_entry` with the active runtime."""
    return cache_storage.save_cache_result_entry(
        csv_path,
        result_entry,
        config,
        _runtime=sys.modules[__name__],
    )


def get_automl_search_spaces(
    config: Optional[dict] = None,
):  # Include neural classifier searches only when explicitly enabled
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
    """Delegate to :func:`automl_pipeline.suggest_hyperparameters_for_model` using the active domain dependencies."""
    return automl_pipeline.suggest_hyperparameters_for_model(
        trial,
        model_name,
        search_spaces,
        _runtime=sys.modules[__name__],
    )


def create_model_from_params(model_name, params, config=None):
    """Delegate to :func:`automl_pipeline.create_model_from_params` using the active domain dependencies."""
    return automl_pipeline.create_model_from_params(
        model_name,
        params,
        config,
        _runtime=sys.modules[__name__],
    )


def automl_cross_validate_model(model, X_train, y_train, cv_folds, trial=None, config=None):
    """Delegate to :func:`automl_pipeline.automl_cross_validate_model` using the active domain dependencies."""
    return automl_pipeline.automl_cross_validate_model(
        model,
        X_train,
        y_train,
        cv_folds,
        trial,
        config,
        _runtime=sys.modules[__name__],
    )


def automl_objective(trial, X_train, y_train, cv_folds, config=None):
    """Delegate to :func:`automl_pipeline.automl_objective` using the active domain dependencies."""
    return automl_pipeline.automl_objective(
        trial,
        X_train,
        y_train,
        cv_folds,
        config,
        _runtime=sys.modules[__name__],
    )


def run_automl_model_search(X_train, y_train, file_path, config=None):
    """Delegate to :func:`automl_pipeline.run_automl_model_search` using the active domain dependencies."""
    return automl_pipeline.run_automl_model_search(
        X_train,
        y_train,
        file_path,
        config,
        _runtime=sys.modules[__name__],
    )


def automl_stacking_objective(trial, X_train, y_train, cv_folds, candidate_models, config=None):
    """Delegate to :func:`automl_pipeline.automl_stacking_objective` using the active domain dependencies."""
    return automl_pipeline.automl_stacking_objective(
        trial,
        X_train,
        y_train,
        cv_folds,
        candidate_models,
        config,
        _runtime=sys.modules[__name__],
    )


def extract_top_automl_models(study, top_n=5):
    """Delegate to :func:`automl_pipeline.extract_top_automl_models` using the active domain dependencies."""
    return automl_pipeline.extract_top_automl_models(
        study,
        top_n,
        _runtime=sys.modules[__name__],
    )


def run_automl_stacking_search(X_train, y_train, model_study, file_path, config=None):
    """Delegate to :func:`automl_pipeline.run_automl_stacking_search` using the active domain dependencies."""
    return automl_pipeline.run_automl_stacking_search(
        X_train,
        y_train,
        model_study,
        file_path,
        config,
        _runtime=sys.modules[__name__],
    )


def build_automl_stacking_model(best_config, config=None):
    """Delegate to :func:`automl_pipeline.build_automl_stacking_model` using the active domain dependencies."""
    return automl_pipeline.build_automl_stacking_model(
        best_config,
        config,
        _runtime=sys.modules[__name__],
    )


def evaluate_automl_model_on_test(model, model_name, X_train, y_train, X_test, y_test, config=None):
    """Delegate to :func:`automl_pipeline.evaluate_automl_model_on_test` using the active domain dependencies."""
    return automl_pipeline.evaluate_automl_model_on_test(
        model,
        model_name,
        X_train,
        y_train,
        X_test,
        y_test,
        config,
        _runtime=sys.modules[__name__],
    )


def export_automl_search_history(study, output_dir, study_name, dataset_file=None):
    """Delegate to :func:`automl_pipeline.export_automl_search_history` using the active domain dependencies."""
    return automl_pipeline.export_automl_search_history(
        study,
        output_dir,
        study_name,
        dataset_file,
        _runtime=sys.modules[__name__],
    )


def export_automl_best_config(
    best_model_name, best_params, test_metrics, stacking_config, output_dir, feature_names, dataset_file=None
):
    """Delegate to :func:`automl_pipeline.export_automl_best_config` using the active domain dependencies."""
    return automl_pipeline.export_automl_best_config(
        best_model_name,
        best_params,
        test_metrics,
        stacking_config,
        output_dir,
        feature_names,
        dataset_file,
        _runtime=sys.modules[__name__],
    )


def export_automl_best_model(model, scaler, output_dir, model_name, feature_names, dataset_file=None):
    """Delegate to :func:`automl_pipeline.export_automl_best_model` using the active domain dependencies."""
    return automl_pipeline.export_automl_best_model(
        model,
        scaler,
        output_dir,
        model_name,
        feature_names,
        dataset_file,
        _runtime=sys.modules[__name__],
    )


def build_automl_results_list(
    best_model_name,
    best_params,
    individual_metrics,
    stacking_metrics,
    stacking_config,
    file_path,
    feature_names,
    n_train,
    n_test,
    config=None,
):
    """Delegate to :func:`automl_pipeline.build_automl_results_list` using the active domain dependencies."""
    return automl_pipeline.build_automl_results_list(
        best_model_name,
        best_params,
        individual_metrics,
        stacking_metrics,
        stacking_config,
        file_path,
        feature_names,
        n_train,
        n_test,
        config,
        _runtime=sys.modules[__name__],
    )


def save_automl_results(csv_path, results_list, config=None):
    """Delegate to :func:`automl_pipeline.save_automl_results` using the active domain dependencies."""
    return automl_pipeline.save_automl_results(
        csv_path,
        results_list,
        config,
        _runtime=sys.modules[__name__],
    )


def run_automl_stacking_phase(X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, model_study, file, config=None):
    """Delegate to :func:`automl_pipeline.run_automl_stacking_phase` using the active domain dependencies."""
    return automl_pipeline.run_automl_stacking_phase(
        X_train_scaled,
        y_train_arr,
        X_test_scaled,
        y_test_arr,
        model_study,
        file,
        config,
        _runtime=sys.modules[__name__],
    )


def export_automl_pipeline_artifacts(
    model_study,
    stacking_study,
    stacking_config,
    stacking_metrics,
    best_model_name,
    best_params,
    individual_metrics,
    best_individual_model,
    scaler,
    file,
    feature_names,
    X_train_scaled,
    y_train_arr,
    automl_output_dir,
    config=None,
):
    """Delegate to :func:`automl_pipeline.export_automl_pipeline_artifacts` using the active domain dependencies."""
    return automl_pipeline.export_automl_pipeline_artifacts(
        model_study,
        stacking_study,
        stacking_config,
        stacking_metrics,
        best_model_name,
        best_params,
        individual_metrics,
        best_individual_model,
        scaler,
        file,
        feature_names,
        X_train_scaled,
        y_train_arr,
        automl_output_dir,
        config,
        _runtime=sys.modules[__name__],
    )


def run_automl_model_search_and_eval(X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, file):
    """Delegate to :func:`automl_pipeline.run_automl_model_search_and_eval` using the active domain dependencies."""
    return automl_pipeline.run_automl_model_search_and_eval(
        X_train_scaled,
        y_train_arr,
        X_test_scaled,
        y_test_arr,
        file,
        _runtime=sys.modules[__name__],
    )


def prepare_automl_training_data(df, config=None):
    """Delegate to :func:`automl_pipeline.prepare_automl_training_data` using the active domain dependencies."""
    return automl_pipeline.prepare_automl_training_data(
        df,
        config,
        _runtime=sys.modules[__name__],
    )


def print_automl_pipeline_header(file):
    """Delegate to :func:`automl_pipeline.print_automl_pipeline_header` using the active domain dependencies."""
    return automl_pipeline.print_automl_pipeline_header(
        file,
        _runtime=sys.modules[__name__],
    )


def run_automl_pipeline(file, df, feature_names, data_source_label="Original", config=None):
    """Delegate to :func:`automl_pipeline.run_automl_pipeline` using the active domain dependencies."""
    return automl_pipeline.run_automl_pipeline(
        file,
        df,
        feature_names,
        data_source_label,
        config,
        _runtime=sys.modules[__name__],
    )


def sanitize_and_verify_feature_selections(
    ga_selected_features, rfe_selected_features, extra_trees_selected_features, feature_names, config=None
):  # Sanitize selector artifacts before matrix slicing
    """
    Sanitize and verify GA, RFE, and Extra Trees feature selections against available features.

    :param ga_selected_features: Features selected by genetic algorithm
    :param rfe_selected_features: Features selected by RFE
    :param extra_trees_selected_features: Features selected by Extra Trees
    :param feature_names: List of available feature names
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple of (sanitized_ga_features, sanitized_rfe_features, sanitized_extra_trees_features)
    """

    return feature_matrix_preparation.sanitize_and_verify_feature_selections(
        ga_selected_features,
        rfe_selected_features,
        extra_trees_selected_features,
        feature_names,
        config,
        CONFIG=CONFIG,
        sanitize_feature_names=sanitize_feature_names,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
        verify_selected_features_exist=verify_selected_features_exist,
    )


def prepare_evaluation_data_splits(
    df, config=None, include_lstm_metadata: bool = False, lstm_source_file: str = "single_file"
):
    """Delegate to :func:`preprocessing_pipeline.prepare_evaluation_data_splits` with the active runtime."""
    _owned_df = [df]
    del df
    return preprocessing_pipeline.prepare_evaluation_data_splits(
        _owned_df,
        config,
        include_lstm_metadata,
        lstm_source_file,
        _runtime=sys.modules[__name__],
    )


def build_evaluation_stacking_model(base_models, config=None):
    """
    Build a StackingClassifier from base models excluding SVM.

    :param base_models: Dictionary of base models
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: StackingClassifier instance
    """

    return feature_matrix_preparation.build_evaluation_stacking_model(
        base_models, config, CONFIG=CONFIG, send_exception_via_telegram=send_exception_via_telegram
    )


def assemble_feature_sets(
    X_train_scaled,
    X_test_scaled,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    file,
    feature_sets_config=None,
    config=None,
):  # Build enabled feature representations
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

    return feature_matrix_preparation.assemble_feature_sets(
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
        apply_pca_transformation=apply_pca_transformation,
        assert_predictive_feature_schema=assert_predictive_feature_schema,
        get_feature_subset=get_feature_subset,
        sanitize_feature_name=sanitize_feature_name,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def iterate_feature_sets_sequentially(
    feature_source_arrays: dict,
    feature_names: List[Any],
    ga_selected_features: Any,
    pca_n_components: Any,
    rfe_selected_features: Any,
    extra_trees_selected_features: Any,
    file: str,
    feature_sets_config: dict,
    config: Optional[dict],
    scaler: Any = None,
    source_files: Optional[List[str]] = None,
    pca_cache_context: Optional[dict] = None,
    pca_input_feature_names: Optional[List[Any]] = None,
    target_feature_mode: Optional[str] = None,
    pca_fit_row_count: Optional[int] = None,
) -> Any:  # Yield feature matrices while carrying exact PCA cache provenance.
    """Delegate to :func:`dataset_evaluation.iterate_feature_sets_sequentially` with the active runtime."""
    yield from dataset_evaluation.iterate_feature_sets_sequentially(
        feature_source_arrays,
        feature_names,
        ga_selected_features,
        pca_n_components,
        rfe_selected_features,
        extra_trees_selected_features,
        file,
        feature_sets_config,
        config,
        scaler,
        source_files,
        pca_cache_context,
        pca_input_feature_names,
        target_feature_mode,
        pca_fit_row_count,
        _runtime=sys.modules[__name__],
    )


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
):  # Build a standardized classifier result entry.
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

    return classifier_result_reporting.build_classifier_result_entry(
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
        get_hardware_specifications=get_hardware_specifications,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        send_exception_via_telegram=send_exception_via_telegram,
        serialize_result_hyperparameters=serialize_result_hyperparameters,
        validate_experiment_runs=validate_experiment_runs,
    )


def build_telegram_combination_header(
    name, model_name, augmentation_ratio=None, hyperparameters_enabled=False, include_model=True, experiment_run=None
):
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

    return best_result_messages.build_telegram_combination_header(
        name,
        model_name,
        augmentation_ratio,
        hyperparameters_enabled,
        include_model,
        experiment_run,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
    )


def build_cached_telegram_result_messages(
    cached_result, feature_set_name, model_name, augmentation_ratio, hyperparameters_enabled, execution_mode_str
):  # Build established cache summary and Telegram text from one persisted result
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

    return best_result_messages.build_cached_telegram_result_messages(
        cached_result,
        feature_set_name,
        model_name,
        augmentation_ratio,
        hyperparameters_enabled,
        execution_mode_str,
        BackgroundColors=BackgroundColors,
        build_telegram_combination_header=build_telegram_combination_header,
        calculate_execution_time=calculate_execution_time,
        format_result_value=format_result_value,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def find_metric_comparison_baselines(task: dict, cache_dict: dict) -> list:
    """Find exact-run comparison rows, preferring the same-hyperparameter original test and default-parameter test."""
    return best_result_messages.find_metric_comparison_baselines(
        task,
        cache_dict,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_result_metric_float=resolve_result_metric_float,
    )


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
        comparisons.append(
            f"vs {label}: Weighted F1: {current_f1 - baseline_f1:+.6f} / Execution Time: {sign}{duration}"
        )
    return f" ({'; '.join(comparisons)})" if comparisons else ""


def resolve_result_metric_float(result_entry: Mapping | pd.Series, metric_name: str) -> Optional[float]:
    """
    Resolve one finite numeric metric from a result entry.

    :param result_entry: Result entry containing persisted metric values.
    :param metric_name: Metric field name to read.
    :return: Finite float value or None when unavailable.
    """

    return best_result_messages.resolve_result_metric_float(result_entry, metric_name)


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
    if value is None or (
        not isinstance(value, (list, dict, tuple, set)) and bool(cast(Any, pd.isna(value)))
    ):  # Detect missing scalar values.
        return "N/A"  # Return explicit missing marker.
    return str(value)  # Return textual fallback for identity fields.


def build_result_identity_lines(result_entry: dict) -> List[str]:
    """
    Build available experiment identity lines from a result row.

    :param result_entry: Result entry containing experiment identity metadata.
    :return: Ordered identity lines.
    """

    return best_result_messages.build_result_identity_lines(result_entry, format_result_value=format_result_value)


def metric_improvement_direction(metric_name: str) -> Optional[str]:
    """
    Resolve whether a metric improves upward or downward.

    :param metric_name: Metric field name.
    :return: Direction label or None when metric semantics are unknown.
    """

    return best_result_messages.metric_improvement_direction(metric_name)


def list_comparable_result_metrics(previous_result: dict, new_result: dict) -> List[str]:
    """
    List comparable numeric metrics available in both result rows.

    :param previous_result: Previous best result entry.
    :param new_result: New result entry.
    :return: Ordered metric field names.
    """

    return best_result_messages.list_comparable_result_metrics(
        previous_result,
        new_result,
        CONFIG=CONFIG,
        get_stacking_results_csv_columns=get_stacking_results_csv_columns,
        metric_improvement_direction=metric_improvement_direction,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def build_metric_comparison_lines(previous_result: dict, new_result: dict) -> List[str]:
    """
    Build metric comparison lines between previous and new results.

    :param previous_result: Previous best result entry.
    :param new_result: New result entry.
    :return: Ordered comparison lines.
    """

    return best_result_messages.build_metric_comparison_lines(
        previous_result,
        new_result,
        list_comparable_result_metrics=list_comparable_result_metrics,
        metric_improvement_direction=metric_improvement_direction,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def build_new_best_result_message(new_result: dict, previous_result: Optional[dict]) -> str:
    """
    Build a dataset-specific new-best result notification.

    :param new_result: Newly completed result entry.
    :param previous_result: Previous dataset-best result entry or None.
    :return: Notification message body.
    """

    return best_result_messages.build_new_best_result_message(
        new_result,
        previous_result,
        CONFIG=CONFIG,
        build_metric_comparison_lines=build_metric_comparison_lines,
        build_result_identity_lines=build_result_identity_lines,
        format_result_value=format_result_value,
        get_stacking_results_csv_columns=get_stacking_results_csv_columns,
        resolve_result_dataset_identity=resolve_result_dataset_identity,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def sanitize_best_artifact_component(value: Any) -> str:  # Build one filesystem-safe artifact directory component.
    """
    Sanitize one best-result artifact directory component.

    :param value: Runtime value used in the directory name.
    :return: Filesystem-safe component preserving safe characters.
    """

    component = re.sub(
        r'[\x00-\x1f<>:"/\\|?*]', "_", str(value).strip()
    )  # Replace control and cross-platform path-unsafe characters only.
    component = component.rstrip(". ")  # Remove Windows-unsafe trailing dots and spaces.
    if component in {"", ".", ".."}:  # Reject empty and traversal components after sanitization.
        raise ValueError(
            f"Invalid best-result artifact component: {value!r}"
        )  # Surface unsafe runtime identity instead of inventing a name.
    return component  # Return deterministic sanitized text.


def build_best_artifact_directory_name(
    result_entry: dict,
) -> str:  # Build the deterministic scientific artifact directory name.
    """
    Build a deterministic directory name from one new-best result.

    :param result_entry: Persisted result row containing experiment identity.
    :return: Deterministic artifact directory name.
    """

    return confusion_matrix_publication.build_best_artifact_directory_name(
        result_entry,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        resolve_result_metric_float=resolve_result_metric_float,
        sanitize_best_artifact_component=sanitize_best_artifact_component,
    )


def sanitize_confusion_matrix_artifact_token(value: Any) -> str:
    """
    Build one deterministic cross-platform filename token.

    :param value: Structured experiment value represented in a filename.
    :return: Filesystem-safe token with meaningful alphanumeric text preserved.
    """

    token = re.sub(r"\s+", "_", str(value).strip())  # Replace locale-independent whitespace with one visible separator.
    token = re.sub(
        r"[^A-Za-z0-9._-]", "_", token
    )  # Replace path separators, control characters, and platform-unsafe punctuation.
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

    return confusion_matrix_publication.build_confusion_matrix_artifact_prefix(
        result_entry,
        normalize_artifact_identity_value=normalize_artifact_identity_value,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        sanitize_confusion_matrix_artifact_token=sanitize_confusion_matrix_artifact_token,
    )


def write_confusion_matrix_artifact_files(
    destination: Path,
    filename_prefix: str,
    raw_matrix: np.ndarray,
    normalized_matrix: np.ndarray,
    class_names: List[str],
    normalized_float_format: str = "%.17g",
) -> List[Path]:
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

    return confusion_matrix_publication.write_confusion_matrix_artifact_files(
        destination, filename_prefix, raw_matrix, normalized_matrix, class_names, normalized_float_format
    )


def confusion_matrix_artifact_set_is_current(
    run_directory: Path,
    filename_prefix: str,
    raw_matrix: np.ndarray,
    normalized_matrix: np.ndarray,
    class_names: List[str],
) -> bool:
    """
    Return whether one complete published artifact set matches exact matrix evidence.

    :param run_directory: Authoritative Run-{Index}-Confusion-Matrix directory.
    :param filename_prefix: Deterministic experiment prefix without its trailing delimiter.
    :param raw_matrix: Expected exact count matrix.
    :param normalized_matrix: Expected true-class normalized matrix.
    :param class_names: Expected readable axis labels.
    :return: True only for four complete matching artifacts.
    """

    return confusion_matrix_publication.confusion_matrix_artifact_set_is_current(
        run_directory, filename_prefix, raw_matrix, normalized_matrix, class_names
    )


def persist_per_run_confusion_matrix_counts(
    result_entry: dict, raw_matrix: Any, class_names: List[str], cache_directory: Path
) -> str:
    """Delegate to :func:`model_artifacts.persist_per_run_confusion_matrix_counts` with the active runtime."""
    return model_artifacts.persist_per_run_confusion_matrix_counts(
        result_entry,
        raw_matrix,
        class_names,
        cache_directory,
        _runtime=sys.modules[__name__],
    )


def persist_per_run_confusion_matrix_artifacts(
    result_entry: dict, y_true: Any, y_pred: Any, label_classes: Any, cache_ref_file: str, config: dict
) -> str:
    """Delegate to :func:`model_artifacts.persist_per_run_confusion_matrix_artifacts` with the active runtime."""
    return model_artifacts.persist_per_run_confusion_matrix_artifacts(
        result_entry,
        y_true,
        y_pred,
        label_classes,
        cache_ref_file,
        config,
        _runtime=sys.modules[__name__],
    )


def persist_per_run_confusion_matrix_artifacts_safely(
    result_entry: dict, y_true: Any, y_pred: Any, label_classes: Any, cache_ref_file: str, config: dict
) -> Optional[str]:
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
        return persist_per_run_confusion_matrix_artifacts(
            result_entry, y_true, y_pred, label_classes, cache_ref_file, config
        )  # Reuse exact in-memory vectors once.
    except Exception as artifact_error:  # Preserve successful experiment persistence while reporting missing evidence.
        print(
            f"{BackgroundColors.YELLOW}[WARNING] Per-run confusion-matrix persistence failed:"
            f" {artifact_error}{Style.RESET_ALL}"
        )  # Emit visible local diagnostics.
        send_exception_via_telegram(
            type(artifact_error), artifact_error, artifact_error.__traceback__
        )  # Reuse established remote error reporting.
        return None  # Report auxiliary artifact failure without mutating the result.


def persist_best_result_artifacts(
    result_entry: dict, y_true: Any, y_pred: Any, label_classes: Any, cache_ref_file: str, config: dict
) -> str:  # Atomically persist one new-best scientific artifact bundle.
    """Delegate to :func:`model_artifacts.persist_best_result_artifacts` with the active runtime."""
    return model_artifacts.persist_best_result_artifacts(
        result_entry,
        y_true,
        y_pred,
        label_classes,
        cache_ref_file,
        config,
        _runtime=sys.modules[__name__],
    )


class ArtifactFingerprintMismatch(ValueError):
    """Signal materially different scientific artifact aggregates."""


def load_exact_artifact_json(file_path: Path) -> Any:
    """
    Load JSON evidence while rejecting duplicate object keys.

    :param file_path: Exact scientific artifact path.
    :return: Parsed JSON value.
    """

    return saved_evaluation_evidence.load_exact_artifact_json(file_path)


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
                _exit_if_coordinator_memory_exhaustion()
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

    saved_evaluation_evidence.validate_saved_artifact_identity(
        result_entry,
        artifact_directory,
        metadata,
        ArtifactFingerprintMismatch=ArtifactFingerprintMismatch,
        build_cache_identity_from_row=build_cache_identity_from_row,
        normalize_artifact_identity_value=normalize_artifact_identity_value,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def load_saved_artifact_class_order(artifact_directory: Path) -> List[str]:
    """
    Load and validate original class order from scientific artifact metadata.

    :param artifact_directory: Exact scientific artifact directory.
    :return: Validated original class labels in encoder order.
    """

    return saved_evaluation_evidence.load_saved_artifact_class_order(
        artifact_directory, load_exact_artifact_json=load_exact_artifact_json
    )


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

    return saved_evaluation_evidence.load_classification_report_recovery(
        report_path,
        class_order,
        ArtifactFingerprintMismatch=ArtifactFingerprintMismatch,
        finite_artifact_number=finite_artifact_number,
        load_exact_artifact_json=load_exact_artifact_json,
    )


def load_validated_confusion_matrix_counts(matrix_path: Path, class_order: List[str]) -> np.ndarray:
    """
    Load exact raw confusion-matrix counts in validated class order.

    :param matrix_path: Raw confusion-matrix CSV path.
    :param class_order: Validated original class order.
    :return: Nonnegative integer count matrix.
    """

    return saved_evaluation_evidence.load_validated_confusion_matrix_counts(matrix_path, class_order)


def load_confusion_matrix_recovery(matrix_path: Path, class_order: List[str]) -> Tuple[float, str, dict]:
    """
    Derive missing F1 metrics and aggregate fingerprint from exact raw counts.

    :param matrix_path: Raw confusion-matrix CSV path.
    :param class_order: Validated original class order.
    :return: Macro F1, deterministic per-class JSON, and full aggregate fingerprint.
    """

    return saved_evaluation_evidence.load_confusion_matrix_recovery(
        matrix_path, class_order, load_validated_confusion_matrix_counts=load_validated_confusion_matrix_counts
    )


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

    saved_evaluation_evidence.validate_recovered_aggregate_fingerprint(
        result_entry,
        fingerprint,
        allow_missing,
        ArtifactFingerprintMismatch=ArtifactFingerprintMismatch,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def recover_saved_evaluation_metrics(result_entry: dict, artifact_root: Path) -> Optional[Tuple[float, str]]:
    """
    Recover missing Macro and per-class F1 from one exact artifact bundle.

    :param result_entry: Canonical historical result row.
    :param artifact_root: Cache-results directory containing scientific bundles.
    :return: Recovered Macro F1 and per-class JSON, or None when no exact bundle exists.
    """

    return saved_evaluation_evidence.recover_saved_evaluation_metrics(
        result_entry,
        artifact_root,
        ArtifactFingerprintMismatch=ArtifactFingerprintMismatch,
        build_best_artifact_directory_name=build_best_artifact_directory_name,
        load_classification_report_recovery=load_classification_report_recovery,
        load_confusion_matrix_recovery=load_confusion_matrix_recovery,
        load_exact_artifact_json=load_exact_artifact_json,
        load_saved_artifact_class_order=load_saved_artifact_class_order,
        validate_output_path=validate_output_path,
        validate_recovered_aggregate_fingerprint=validate_recovered_aggregate_fingerprint,
        validate_saved_artifact_identity=validate_saved_artifact_identity,
    )


def persist_saved_raw_confusion_matrix_if_available(result_entry: dict, artifact_root: Path) -> bool:
    """
    Publish a validated Task 3 raw matrix into the per-run artifact layout.

    :param result_entry: Canonical historical result row.
    :param artifact_root: Cache-results directory containing scientific bundles.
    :return: True when an exact raw matrix was validated and published or reused.
    """

    return saved_evaluation_evidence.persist_saved_raw_confusion_matrix_if_available(
        result_entry,
        artifact_root,
        build_best_artifact_directory_name=build_best_artifact_directory_name,
        load_confusion_matrix_recovery=load_confusion_matrix_recovery,
        load_exact_artifact_json=load_exact_artifact_json,
        load_saved_artifact_class_order=load_saved_artifact_class_order,
        load_validated_confusion_matrix_counts=load_validated_confusion_matrix_counts,
        persist_per_run_confusion_matrix_counts=persist_per_run_confusion_matrix_counts,
        validate_output_path=validate_output_path,
        validate_recovered_aggregate_fingerprint=validate_recovered_aggregate_fingerprint,
        validate_saved_artifact_identity=validate_saved_artifact_identity,
    )


def per_class_f1_value_is_valid(value: Any) -> bool:
    """
    Return whether one persisted per-class F1 payload is complete and finite.

    :param value: Persisted JSON text or decoded value.
    :return: True when value follows Task 1 per-class metric schema.
    """

    return saved_evaluation_evidence.per_class_f1_value_is_valid(value, has_serialized_value=has_serialized_value)


def backfill_saved_evaluation_metrics(result_df: pd.DataFrame, artifact_root: Path) -> Tuple[pd.DataFrame, int]:
    """
    Fill missing historical Macro and per-class F1 from exact saved artifacts.

    :param result_df: Canonical cache or final-result DataFrame.
    :param artifact_root: Cache-results directory containing scientific bundles.
    :return: Updated DataFrame and number of rows recovered.
    """

    return saved_evaluation_evidence.backfill_saved_evaluation_metrics(
        result_df,
        artifact_root,
        BackgroundColors=BackgroundColors,
        per_class_f1_value_is_valid=per_class_f1_value_is_valid,
        persist_saved_raw_confusion_matrix_if_available=persist_saved_raw_confusion_matrix_if_available,
        recover_saved_evaluation_metrics=recover_saved_evaluation_metrics,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def extract_stacking_model_artifact_context(metadata: dict) -> dict:
    """
    Extract the identity-bound classifier context from companion metadata.

    :param metadata: Parsed classifier companion metadata.
    :return: Exact schema-version-one artifact context.
    """

    return historical_model_recovery.extract_stacking_model_artifact_context(metadata)


def discover_stacking_model_artifacts(
    csv_path: str, config: dict, artifact_metadata_cache: Optional[dict] = None
) -> List[Tuple[Path, dict, dict]]:
    """
    Discover identity-bearing classifier metadata for one stacking result reference.

    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param artifact_metadata_cache: Optional dataset-local metadata candidate cache.
    :return: Metadata path, full metadata, and artifact context tuples.
    """

    return historical_model_recovery.discover_stacking_model_artifacts(
        csv_path,
        config,
        artifact_metadata_cache,
        extract_stacking_model_artifact_context=extract_stacking_model_artifact_context,
        get_stacking_output_dir=get_stacking_output_dir,
        load_exact_artifact_json=load_exact_artifact_json,
    )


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
    return (  # Distinguish combinations sharing one experiment identifier.
        f"Run {run_value} | {model_name} | {feature_set} | {hyperparameter_mode} | Experiment ID: {experiment_id}"
    )


def describe_stacking_model_context_mismatch(
    result_entry: dict, csv_path: str, metadata: dict, context: dict
) -> Optional[str]:
    """
    Describe the first decisive incompatibility between one row and artifact context.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param metadata: Complete classifier companion metadata.
    :param context: Exact hashed artifact context.
    :return: Deterministic incompatibility reason, or None for an exact match.
    """

    return historical_model_recovery.describe_stacking_model_context_mismatch(
        result_entry,
        csv_path,
        metadata,
        context,
        LabelEncoder=LabelEncoder,
        PCA=PCA,
        StandardScaler=StandardScaler,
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

    return historical_model_recovery.stacking_model_context_matches_result(
        result_entry,
        csv_path,
        metadata,
        context,
        LabelEncoder=LabelEncoder,
        PCA=PCA,
        StandardScaler=StandardScaler,
        normalize_artifact_identity_value=normalize_artifact_identity_value,
        normalize_metadata_for_json=normalize_metadata_for_json,
        parse_historical_feature_names=parse_historical_feature_names,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def resolve_historical_stacking_model_artifact(
    result_entry: dict,
    csv_path: str,
    config: dict,
    artifacts: Optional[List[Tuple[Path, dict, dict]]] = None,
    artifact_metadata_cache: Optional[dict] = None,
) -> Tuple[Path, dict, dict, str]:
    """Delegate to :func:`model_artifacts.resolve_historical_stacking_model_artifact` with the active runtime."""
    return model_artifacts.resolve_historical_stacking_model_artifact(
        result_entry,
        csv_path,
        config,
        artifacts,
        artifact_metadata_cache,
        _runtime=sys.modules[__name__],
    )


def backfill_exported_model_filenames(
    result_df: pd.DataFrame, csv_path: str, config: dict, artifact_metadata_cache: Optional[dict] = None
) -> Tuple[pd.DataFrame, dict]:
    """
    Fill missing historical model basenames from exact companion metadata.

    :param result_df: Canonical cache or final-result DataFrame.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param artifact_metadata_cache: Optional shared dataset-local metadata candidate cache.
    :return: Updated DataFrame and provenance recovery outcome counts.
    """

    return historical_model_recovery.backfill_exported_model_filenames(
        result_df,
        csv_path,
        config,
        artifact_metadata_cache,
        BackgroundColors=BackgroundColors,
        format_historical_model_recovery_identity=format_historical_model_recovery_identity,
        has_serialized_value=has_serialized_value,
        resolve_historical_stacking_model_artifact=resolve_historical_stacking_model_artifact,
        verbose_output=verbose_output,
    )


def reconstruct_historical_test_population(
    context: dict,
    loaded_bundle: dict,
    evaluation_df: pd.DataFrame,
    evaluation_source_files: List[str],
    evaluation_attack_types: Any,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Reconstruct one exact historical test partition from the loaded evaluation population.

    :param context: Validated classifier artifact context.
    :param loaded_bundle: Strictly validated fitted classifier bundle.
    :param evaluation_df: Already-loaded production evaluation DataFrame.
    :param evaluation_source_files: Ordered source files used to build the loaded DataFrame.
    :param evaluation_attack_types: Loaded combined-files attack scope, or None for separate files.
    :return: Test row indices, encoded test labels, and training sample count.
    """

    return historical_model_recovery.reconstruct_historical_test_population(
        context,
        loaded_bundle,
        evaluation_df,
        evaluation_source_files,
        evaluation_attack_types,
        feature_columns_without_lstm_metadata=feature_columns_without_lstm_metadata,
        is_lstm_metadata_column=is_lstm_metadata_column,
        normalize_metadata_for_json=normalize_metadata_for_json,
        train_test_split=train_test_split,
    )


@contextmanager
def report_historical_recovery_stage(
    result_entry: dict,
    progress: str,
    stage: str,
    config: dict,
    start_detail: str = "",
    completed_detail: str = "",
    heartbeat: bool = True,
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
        None,
        "Historical recovery",
        calculate_execution_time,  # Keep training-specific fields absent.
        output_stream=sys.stdout,
        heartbeat=heartbeat,  # Emit stage activity to the active logger.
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
    result_entry: dict,
    csv_path: str,
    config: dict,
    artifacts: Optional[List[Tuple[Path, dict, dict]]],
    evaluation_data_cache: dict,
    evaluation_df: pd.DataFrame,
    evaluation_source_files: List[str],
    evaluation_attack_types: Any,
    progress: str,
    missing_metric_fields: List[str],
    artifact_metadata_cache: Optional[dict] = None,
) -> Tuple[dict, str]:
    """Delegate to :func:`model_artifacts.recover_metrics_from_stacking_model` with the active runtime."""
    return model_artifacts.recover_metrics_from_stacking_model(
        result_entry,
        csv_path,
        config,
        artifacts,
        evaluation_data_cache,
        evaluation_df,
        evaluation_source_files,
        evaluation_attack_types,
        progress,
        missing_metric_fields,
        artifact_metadata_cache,
        _runtime=sys.modules[__name__],
    )


def backfill_saved_model_metrics(
    result_df: pd.DataFrame,
    csv_path: str,
    config: dict,
    evaluation_df: pd.DataFrame,
    evaluation_source_files: List[str],
    evaluation_attack_types: Any,
    cache_dict: dict,
    model_metric_cache: Optional[dict] = None,
    evaluation_data_cache: Optional[dict] = None,
    artifact_metadata_cache: Optional[dict] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Delegate to :func:`model_artifacts.backfill_saved_model_metrics` with the active runtime."""
    return model_artifacts.backfill_saved_model_metrics(
        result_df,
        csv_path,
        config,
        evaluation_df,
        evaluation_source_files,
        evaluation_attack_types,
        cache_dict,
        model_metric_cache,
        evaluation_data_cache,
        artifact_metadata_cache,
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

    historical_model_recovery.synchronize_historical_recovery_to_final(
        csv_path,
        result_entry,
        config,
        build_cache_identity_from_row=build_cache_identity_from_row,
        cache_file_lock=cache_file_lock,
        get_cache_backup_path=get_cache_backup_path,
        get_current_experiment_run=get_current_experiment_run,
        get_stacking_results_file_path=get_stacking_results_file_path,
        has_serialized_value=has_serialized_value,
        normalize_final_results_dataframe=normalize_final_results_dataframe,
        per_class_f1_value_is_valid=per_class_f1_value_is_valid,
        persist_final_results_dataframe_atomically=persist_final_results_dataframe_atomically,
        read_validated_final_results_file=read_validated_final_results_file,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def recover_loaded_cache_model_metrics(
    csv_path: str,
    evaluation_df: pd.DataFrame,
    evaluation_source_files: List[str],
    evaluation_attack_types: Any,
    config: dict,
    run_numbers: Optional[List[int]] = None,
) -> dict:
    """Delegate to :func:`model_artifacts.recover_loaded_cache_model_metrics` with the active runtime."""
    return model_artifacts.recover_loaded_cache_model_metrics(
        csv_path,
        evaluation_df,
        evaluation_source_files,
        evaluation_attack_types,
        config,
        run_numbers,
        _runtime=sys.modules[__name__],
    )


def persist_best_result_artifacts_safely(
    result_entry: dict, y_true: Any, y_pred: Any, label_classes: Any, cache_ref_file: str, config: dict
) -> Optional[str]:  # Persist artifacts without changing durable experiment success.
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
        artifact_path = persist_best_result_artifacts(
            result_entry, y_true, y_pred, label_classes, cache_ref_file, config
        )  # Persist exact evaluation evidence atomically.
        print(
            f"{BackgroundColors.GREEN}[NEW BEST ARTIFACTS] Saved scientific evaluation bundle:"
            f" {BackgroundColors.CYAN}{artifact_path}{Style.RESET_ALL}"
        )  # Report successful bundle publication.
        return artifact_path  # Return published path to callers needing confirmation.
    except Exception as artifact_error:  # Preserve valid cached result when auxiliary artifact writing fails.
        print(
            f"{BackgroundColors.YELLOW}[WARNING] New-best scientific artifact persistence failed:"
            f" {artifact_error}{Style.RESET_ALL}"
        )  # Make artifact failure visible in production logs.
        send_exception_via_telegram(
            type(artifact_error), artifact_error, artifact_error.__traceback__
        )  # Reuse established remote failure reporting.
        return None  # Report artifact failure without altering metrics or cache state.


def register_known_best_result(result_entry: dict) -> None:
    """Delegate to :func:`notification_coordinator.register_known_best_result` using the active domain dependencies."""
    return notification_coordinator.register_known_best_result(
        result_entry,
        _runtime=sys.modules[__name__],
    )


def initialize_new_best_result_state(
    reference_path: str, cache_dict: Optional[dict], config: Optional[dict] = None
) -> None:
    """
    Delegate to :func:`notification_coordinator.initialize_new_best_result_state` using the active domain dependencies.
    """
    return notification_coordinator.initialize_new_best_result_state(
        reference_path,
        cache_dict,
        config,
        _runtime=sys.modules[__name__],
    )


def notify_new_best_result_if_applicable(
    result_entry: dict,
    y_true: Any = None,
    y_pred: Any = None,
    label_classes: Any = None,
    cache_ref_file: Optional[str] = None,
    config: Optional[dict] = None,
) -> bool:  # Compare through existing semantics and optionally persist exact evaluation evidence.
    """
    Delegate to :func:`notification_coordinator.notify_new_best_result_if_applicable` using the active domain
    dependencies.
    """
    return notification_coordinator.notify_new_best_result_if_applicable(
        result_entry,
        y_true,
        y_pred,
        label_classes,
        cache_ref_file,
        config,
        _runtime=sys.modules[__name__],
    )


def build_feature_process_notification_result(
    result_entry: dict,
) -> dict:  # Reduce one persisted result to small Telegram fields
    """
    Delegate to :func:`notification_coordinator.build_feature_process_notification_result` using the active domain
    dependencies.
    """
    return notification_coordinator.build_feature_process_notification_result(
        result_entry,
        _runtime=sys.modules[__name__],
    )


def describe_process_exit_signal(
    exitcode: Optional[int],
) -> Optional[str]:  # Resolve a multiprocessing negative exit code to a signal name
    """Delegate to :func:`runtime_recovery.describe_process_exit_signal` using the active domain dependencies."""
    return runtime_recovery.describe_process_exit_signal(
        exitcode,
        _runtime=sys.modules[__name__],
    )


def capture_stacking_resource_diagnostics(
    context: Optional[dict] = None,
) -> dict:  # Capture failure-time memory, swap, process, and cgroup facts
    """
    Delegate to :func:`runtime_recovery.capture_stacking_resource_diagnostics` using the active domain dependencies.
    """
    return runtime_recovery.capture_stacking_resource_diagnostics(
        context,
        _runtime=sys.modules[__name__],
    )


def build_stacking_failure_notification(
    category: str, exception: Optional[BaseException], context: Optional[dict] = None
) -> str:  # Build one contextual Telegram failure report
    """Delegate to :func:`runtime_recovery.build_stacking_failure_notification` using the active domain dependencies."""
    return runtime_recovery.build_stacking_failure_notification(
        category,
        exception,
        context,
        _runtime=sys.modules[__name__],
    )


def build_failure_combination_details(
    task: Optional[dict],
) -> dict:  # Build full failing-combination details from authoritative task metadata.
    """Delegate to :func:`runtime_recovery.build_failure_combination_details` using the active domain dependencies."""
    return runtime_recovery.build_failure_combination_details(
        task,
        _runtime=sys.modules[__name__],
    )


def format_failure_combination_details(task: Optional[dict]) -> List[str]:  # Format full failing-combination details.
    """Delegate to :func:`runtime_recovery.format_failure_combination_details` using the active domain dependencies."""
    return runtime_recovery.format_failure_combination_details(
        task,
        _runtime=sys.modules[__name__],
    )


def canonicalize_skip_rule_text(rule_text: str) -> str:  # Canonicalize one skip rule through the existing parser.
    """Delegate to :func:`runtime_recovery.canonicalize_skip_rule_text` using the active domain dependencies."""
    return runtime_recovery.canonicalize_skip_rule_text(
        rule_text,
        _runtime=sys.modules[__name__],
    )


def schedule_oom_restart_if_needed(
    failure: dict, task: Optional[dict], process_payload: dict, failure_context: dict
) -> dict:  # Schedule one exact OOM restart when safe.
    """Delegate to :func:`runtime_recovery.schedule_oom_restart_if_needed` using the active domain dependencies."""
    return runtime_recovery.schedule_oom_restart_if_needed(
        failure,
        task,
        process_payload,
        failure_context,
        _runtime=sys.modules[__name__],
    )


def report_stacking_execution_failure(
    category: str, exception: Optional[BaseException] = None, context: Optional[dict] = None
) -> bool:  # Send one deduplicated stacking failure notification
    """Delegate to :func:`runtime_recovery.report_stacking_execution_failure` using the active domain dependencies."""
    return runtime_recovery.report_stacking_execution_failure(
        category,
        exception,
        context,
        _runtime=sys.modules[__name__],
    )


def build_feature_process_training_start_message(
    task: dict, dynamic_total: int, eta_label: str, resource_snapshot: Optional[dict] = None
) -> str:  # Build one classifier training-start Telegram message.
    """
    Delegate to :func:`notification_coordinator.build_feature_process_training_start_message` using the active domain
    dependencies.
    """
    return notification_coordinator.build_feature_process_training_start_message(
        task,
        dynamic_total,
        eta_label,
        resource_snapshot,
        _runtime=sys.modules[__name__],
    )


def build_feature_process_training_eta_message(
    task: dict, dynamic_total: int, eta_label: str, resource_snapshot: Optional[dict] = None
) -> str:  # Build one classifier training-ETA Telegram message
    """
    Delegate to :func:`notification_coordinator.build_feature_process_training_eta_message` using the active domain
    dependencies.
    """
    return notification_coordinator.build_feature_process_training_eta_message(
        task,
        dynamic_total,
        eta_label,
        resource_snapshot,
        _runtime=sys.modules[__name__],
    )


def send_feature_process_training_start_notification(
    status: dict,
    tasks_by_global_id: dict,
    dynamic_total: int,
    notified_training_start_global_ids: set,
    training_start_unavailable_global_ids: set,
    notification_acknowledgements: dict,
) -> bool:  # Send one coordinator-owned classifier training-start notification
    """
    Delegate to :func:`notification_coordinator.send_feature_process_training_start_notification` using the active
    domain dependencies.
    """
    return notification_coordinator.send_feature_process_training_start_notification(
        status,
        tasks_by_global_id,
        dynamic_total,
        notified_training_start_global_ids,
        training_start_unavailable_global_ids,
        notification_acknowledgements,
        _runtime=sys.modules[__name__],
    )


def send_feature_process_training_eta_notification(
    status: dict,
    tasks_by_global_id: dict,
    dynamic_total: int,
    notified_training_eta_global_ids: set,
    training_start_unavailable_global_ids: set,
) -> bool:  # Send one coordinator-owned classifier training-ETA notification
    """
    Delegate to :func:`notification_coordinator.send_feature_process_training_eta_notification` using the active domain
    dependencies.
    """
    return notification_coordinator.send_feature_process_training_eta_notification(
        status,
        tasks_by_global_id,
        dynamic_total,
        notified_training_eta_global_ids,
        training_start_unavailable_global_ids,
        _runtime=sys.modules[__name__],
    )


def send_feature_process_result_notification(
    task: dict,
    result_entry: dict,
    event: str,
    dynamic_total: int,
    notified_global_ids: set,
    new_best_decision: Any = None,
) -> bool:  # Send one coordinator-owned result notification and publish its best-result decision.
    """
    Delegate to :func:`notification_coordinator.send_feature_process_result_notification` using the active domain
    dependencies.
    """
    return notification_coordinator.send_feature_process_result_notification(
        task,
        result_entry,
        event,
        dynamic_total,
        notified_global_ids,
        new_best_decision,
        _runtime=sys.modules[__name__],
    )


def handle_feature_process_result_notification(
    status: dict,
    tasks_by_global_id: dict,
    dynamic_total: int,
    notified_global_ids: set,
    notification_acknowledgements: dict,
    new_best_decisions: Optional[dict] = None,
) -> bool:  # Handle one small worker result event and return authoritative best state.
    """
    Delegate to :func:`notification_coordinator.handle_feature_process_result_notification` using the active domain
    dependencies.
    """
    return notification_coordinator.handle_feature_process_result_notification(
        status,
        tasks_by_global_id,
        dynamic_total,
        notified_global_ids,
        notification_acknowledgements,
        new_best_decisions,
        _runtime=sys.modules[__name__],
    )


def submit_classifier_evaluations_to_pool(
    executor,
    individual_models,
    current_combination,
    name,
    X_train_df,
    y_train,
    X_test_df,
    y_test,
    file,
    scaler,
    subset_feature_names,
    total_steps,
    augmentation_ratio=None,
    hyperparameters_enabled=False,
):
    """
    Submit each individual classifier to the thread pool executor and return the futures map alongside the updated
    combination counter.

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
    :return: Tuple of (future_to_model, current_combination) where future_to_model maps each submitted future to its
        (model_name, model_class, combination_index) metadata.
    """

    future_to_model = {}  # Map futures to (model_name, model_class, combination_index)
    for model_name, model in individual_models.items():  # Iterate over each individual model
        artifact_feature_set = (  # Keep exported/resumed model artifacts isolated by HP mode
            f"{name} - {'Optimized Hyperparameters' if hyperparameters_enabled else 'Default Hyperparameters'}"
        )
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
        future_to_model[future] = (
            model_name,
            model.__class__.__name__,
            current_combination,
        )  # Store future with metadata
        current_combination += 1  # Advance the global combination counter
    return future_to_model, current_combination  # Return futures map and updated combination counter


def collect_classifier_results_from_futures(
    future_to_model,
    individual_models,
    name,
    X_test_subset,
    X_train_n_cols,
    file,
    execution_mode_str,
    attack_types_combined,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    y_train,
    y_test,
    hyperparams_map,
    subset_feature_names,
    total_steps,
    progress_bar,
    config,
):
    """
    Collect results from completed classifier futures, build standardized result entries, and optionally run
    explainability for each model.

    :param future_to_model: Dictionary mapping futures to (model_name, model_class, combination_index) metadata.
    :param individual_models: Dictionary mapping model names to model instances, used for explainability retrieval.
    :param name: Name of the current feature set being evaluated.
    :param X_test_subset: Test feature array passed to the explainability pipeline.
    :param X_train_n_cols: Number of training columns used for result entry metadata.
    :param file: Path to the dataset file for result metadata and explainability output.
    :param execution_mode_str: Execution mode string ('separate_files' or 'combined_files').
    :param attack_types_combined: List of attack types for combined files evaluation, or None for separate files
        evaluation.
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
            model_class,
            file,
            execution_mode_str,
            attack_types_combined,
            name,
            "Individual",
            model_name,
            data_source_label,
            experiment_id,
            experiment_mode,
            augmentation_ratio,
            X_train_n_cols,
            len(y_train),
            len(y_test),
            metrics,
            subset_feature_names,
            hyperparams_map=hyperparams_map,
            hyperparameters_enabled=bool(hyperparams_map),
            effective_hyperparameters=serialize_effective_estimator_parameters(individual_models[model_name]),
            experiment_run=get_current_experiment_run(config),  # Persist the active run on individual result rows.
        )  # Build standardized result entry for this individual classifier
        results_dict[(name, model_name)] = result_entry  # Store result keyed by (feature_set, model_name)
        progress_bar.update(1)  # Advance progress bar by one step

        if (
            config.get("explainability", {}).get("enabled", False) and experiment_mode == "original_only"
        ):  # Only queue explainability on original data
            try:  # Attempt to dispatch explainability for this model.
                trained_model = individual_models[model_name]  # Retrieve trained model object for snapshotting
                schedule_explainability_job(
                    trained_model,
                    model_name,
                    X_test_subset,
                    y_test,
                    subset_feature_names,
                    file,
                    name,
                    execution_mode_str,
                    config,
                    experiment_mode,
                    bool(hyperparams_map),
                    training_ram_stats=None,
                )  # Dispatch synchronous explainability when legacy future path lacks RAM statistics.
            except Exception as e:  # If explainability queueing fails
                verbose_output(
                    f"{BackgroundColors.YELLOW}Explainability failed for {model_name}: {e}{Style.RESET_ALL}",
                    config=config,
                )  # Log explainability failure before propagation.
                raise  # Preserve explainability failure propagation.
    return results_dict  # Return accumulated result entries


def recover_cached_individual_classifier_result(
    cache_dict,
    execution_mode_str,
    data_source_label,
    experiment_mode,
    augmentation_ratio,
    attack_types_combined,
    feature_set_name,
    model_name,
    results_dict,
    current_combination,
    total_steps,
    progress_bar,
    hyperparameters_enabled=False,
    expected_n_features=None,
    expected_feature_names=None,
    expected_n_samples_train=None,
    expected_n_samples_test=None,
):  # Recover a cached classifier result only when its evaluated data shape matches.
    """Delegate to :func:`classifier_execution.recover_cached_individual_classifier_result` with the active runtime."""
    return classifier_execution.recover_cached_individual_classifier_result(
        cache_dict,
        execution_mode_str,
        data_source_label,
        experiment_mode,
        augmentation_ratio,
        attack_types_combined,
        feature_set_name,
        model_name,
        results_dict,
        current_combination,
        total_steps,
        progress_bar,
        hyperparameters_enabled,
        expected_n_features,
        expected_feature_names,
        expected_n_samples_train,
        expected_n_samples_test,
        _runtime=sys.modules[__name__],
    )


def schedule_cached_classifier_explainability(
    model_prototype,
    model_name,
    X_test,
    y_test,
    subset_feature_names,
    file,
    feature_set_name,
    execution_mode_str,
    attack_types_combined,
    experiment_mode,
    hyperparameters_enabled,
    config,
    source_files,
    target_column,
    input_feature_names,
    label_encoder,
    transformer,
):
    """Delegate to :func:`classifier_execution.schedule_cached_classifier_explainability` with the active runtime."""
    return classifier_execution.schedule_cached_classifier_explainability(
        model_prototype,
        model_name,
        X_test,
        y_test,
        subset_feature_names,
        file,
        feature_set_name,
        execution_mode_str,
        attack_types_combined,
        experiment_mode,
        hyperparameters_enabled,
        config,
        source_files,
        target_column,
        input_feature_names,
        label_encoder,
        transformer,
        _runtime=sys.modules[__name__],
    )


def run_individual_classifiers_for_feature_set(
    name,
    individual_models,
    X_train_df,
    y_train,
    X_test_df,
    y_test,
    X_test_subset,
    X_train_n_cols,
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
    subset_feature_names,
    total_steps,
    current_combination,
    progress_bar,
    config=None,
    cache_dict=None,
    cache_ref_file=None,
    hyperparameters_enabled=False,
    train_row_metadata: Optional[pd.DataFrame] = None,
    test_row_metadata: Optional[pd.DataFrame] = None,
    preprocessing_time_s: Optional[float] = None,
    pending_run_duration_tasks: Optional[List[dict]] = None,
):
    """Delegate to :func:`classifier_execution.run_individual_classifiers_for_feature_set` with the active runtime."""
    return classifier_execution.run_individual_classifiers_for_feature_set(
        name,
        individual_models,
        X_train_df,
        y_train,
        X_test_df,
        y_test,
        X_test_subset,
        X_train_n_cols,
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
        subset_feature_names,
        total_steps,
        current_combination,
        progress_bar,
        config,
        cache_dict,
        cache_ref_file,
        hyperparameters_enabled,
        train_row_metadata,
        test_row_metadata,
        preprocessing_time_s,
        pending_run_duration_tasks,
        _runtime=sys.modules[__name__],
    )


def run_stacking_evaluation_for_feature_set(
    name,
    stacking_model,
    X_train_df,
    y_train,
    X_test_df,
    y_test,
    X_test_subset,
    X_train_n_cols,
    file,
    execution_mode_str,
    attack_types_combined,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    scaler,
    label_encoder,
    transformer,
    input_feature_names,
    target_column,
    source_files,
    subset_feature_names,
    total_steps,
    current_combination,
    progress_bar,
    config=None,
    cache_dict=None,
    cache_ref_file=None,
    hyperparameters_enabled=False,
    preprocessing_time_s: Optional[float] = None,
    pending_run_duration_tasks: Optional[List[dict]] = None,
):
    """Delegate to :func:`classifier_execution.run_stacking_evaluation_for_feature_set` with the active runtime."""
    return classifier_execution.run_stacking_evaluation_for_feature_set(
        name,
        stacking_model,
        X_train_df,
        y_train,
        X_test_df,
        y_test,
        X_test_subset,
        X_train_n_cols,
        file,
        execution_mode_str,
        attack_types_combined,
        data_source_label,
        experiment_id,
        experiment_mode,
        augmentation_ratio,
        scaler,
        label_encoder,
        transformer,
        input_feature_names,
        target_column,
        source_files,
        subset_feature_names,
        total_steps,
        current_combination,
        progress_bar,
        config,
        cache_dict,
        cache_ref_file,
        hyperparameters_enabled,
        preprocessing_time_s,
        pending_run_duration_tasks,
        _runtime=sys.modules[__name__],
    )


def print_dataset_evaluation_header(
    data_source_label,
    evaluation_plan,
    execution_mode_str,
    attack_types_combined,
    cached_results=None,
    pending_by_feature=None,
    skip_summary=None,
):  # Print one cache-aware eligible-plan header.
    """Delegate to :func:`reporting_pipeline.print_dataset_evaluation_header` with the active runtime."""
    return reporting_pipeline.print_dataset_evaluation_header(
        data_source_label,
        evaluation_plan,
        execution_mode_str,
        attack_types_combined,
        cached_results,
        pending_by_feature,
        skip_summary,
        _runtime=sys.modules[__name__],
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
        subset_feature_names_list
        if subset_feature_names_list
        else [f"feature_{i}" for i in range(X_train_subset.shape[1])]
    )  # Use actual feature names or generate generic ones


def align_feature_names_to_array(X_subset, feature_names, label):
    """
    Align a feature name list to match the number of columns in a feature array.

    :param X_subset: Feature array whose column count is the authoritative shape.
    :param feature_names: List of feature names to align against the array shape.
    :param label: Label string used in the warning message to identify which array is being aligned.
    :return: Feature name list whose length exactly matches X_subset.shape[1].
    """

    return feature_matrix_preparation.align_feature_names_to_array(
        X_subset, feature_names, label, BackgroundColors=BackgroundColors
    )


def convert_subset_to_dataframes(X_train_subset, X_test_subset, subset_feature_names):
    """
    Convert training and test feature arrays to DataFrames using the provided feature name list.

    :param X_train_subset: Training feature array to wrap in a DataFrame.
    :param X_test_subset: Test feature array to wrap in a DataFrame.
    :param subset_feature_names: List of column names to assign to both DataFrames.
    :return: Tuple of (X_train_df, X_test_df) DataFrames with named columns.
    """

    return feature_matrix_preparation.convert_subset_to_dataframes(
        X_train_subset, X_test_subset, subset_feature_names, align_feature_names_to_array=align_feature_names_to_array
    )


def initialize_evaluation_run_state(base_models, feature_sets, data_source_label, stacking_enabled=True):
    """
    Build the individual model map, compute total evaluation steps, create the progress bar, and initialize result
    containers.

    :param base_models: Dictionary of base model name to model instance pairs used for individual evaluation.
    :param feature_sets: Ordered dictionary of feature set name to (X_train_subset, X_test_subset, feature_names)
        tuples.
    :param data_source_label: String label for the current data source displayed in the progress bar description.
    :return: Tuple of (individual_models, total_steps, progress_bar, all_results, current_combination) ready for the
        evaluation loop.
    """

    return feature_matrix_preparation.initialize_evaluation_run_state(
        base_models, feature_sets, data_source_label, stacking_enabled, tqdm=tqdm
    )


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
        stacking_enabled,
        config,
        cache_dict,
        cache_ref_file,
        hyperparameters_enabled,
        train_row_metadata,
        test_row_metadata,
        preprocessing_time_s,
        pending_run_duration_tasks,
        _runtime=sys.modules[__name__],
    )


def select_disk_synthetic_training_rows(source, y_train, label_encoder, augmentation_ratio, config):
    """Use the established deterministic class quotas and ordered row selection."""
    candidate_labels = encode_known_synthetic_labels(source.labels, label_encoder.classes_)
    selected_positions = select_synthetic_training_indices(
        candidate_labels, y_train, augmentation_ratio, config=config, class_labels=label_encoder.classes_
    )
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
    # Preserve optional Extra Trees feature selection artifact without breaking legacy positional calls.
    extra_trees_selected_features=None,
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
        file,
        _owned_df,
        feature_names,
        ga_selected_features,
        pca_n_components,
        rfe_selected_features,
        base_models,
        data_source_label,
        hyperparams_map,
        experiment_id,
        experiment_mode,
        augmentation_ratio,
        execution_mode_str,
        attack_types_combined,
        _owned_df_augmented_for_training,
        _owned_df_augmented_for_testing,
        config,
        cache_ref_file,
        hyperparameters_enabled,
        grid_progress,
        source_files,
        artifact_recovery_target,
        feature_mode_name,
        extra_trees_selected_features,
        planned_classifier_names,
        prepared_original_splits,
        _runtime=sys.modules[__name__],
    )


def determine_files_to_process(csv_file, input_path, config=None):
    """Determines which files to process based on CLI override or directory scan."""
    return path_orchestration.determine_files_to_process(
        csv_file,
        input_path,
        config,
        _runtime=sys.modules[__name__],
    )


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
            f"{BackgroundColors.GREEN}Verifying if dataset combination is needed...{Style.RESET_ALL}", config=config
        )  # Output the verbose message

        process_entire_dataset = config.get("execution", {}).get(
            "process_entire_dataset", False
        )  # Get process entire dataset flag from config

        if process_entire_dataset and len(files_to_process) > 1:  # If combining is enabled and multiple files exist
            verbose_output(
                f"{BackgroundColors.GREEN}Attempting to combine"
                f" {BackgroundColors.CYAN}{len(files_to_process)}{BackgroundColors.GREEN} dataset"
                f" files...{Style.RESET_ALL}",
                config=config,
            )  # Output the verbose message
            result = combine_dataset_files(files_to_process, config=config)  # Attempt to combine all files
            if result is not None:  # If combination was successful
                combined_df, combined_target_col = result  # Unpack the combined dataframe and target column
                combined_file_for_features = files_to_process[0]  # Use first file for feature selection metadata
                files_to_process = ["combined"]  # Replace file list with single "combined" entry
                return (
                    combined_df,
                    combined_file_for_features,
                    files_to_process,
                )  # Return combined data and updated file list
            else:  # If combination failed
                print(
                    f"{BackgroundColors.YELLOW}Warning: Could not combine dataset files. Processing"
                    f" individually.{Style.RESET_ALL}"
                )  # Output warning message

        return (None, None, files_to_process)  # Return original file list unchanged
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def load_and_preprocess_dataset(file, combined_df, config=None):
    """Delegate to :func:`dataset_evaluation.load_and_preprocess_dataset` with the active runtime."""
    return dataset_evaluation.load_and_preprocess_dataset(
        file,
        combined_df,
        config,
        _runtime=sys.modules[__name__],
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
            f"{BackgroundColors.GREEN}Preparing models with hyperparameters for:"
            f" {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        base_models = get_models(config=config)  # Get the base models with default parameters

        hp_params_map = {}  # Initialize empty hyperparameters mapping
        hp_results_raw = extract_hyperparameter_optimization_results(
            file_path, config=config
        )  # Extract hyperparameter optimization results

        if hp_results_raw:  # If results were found, extract the params mapping and apply
            hp_params_map = {
                k: v.get("best_params") if isinstance(v, dict) else v for k, v in hp_results_raw.items()
            }  # Extract only the best_params mapping
            base_models = apply_hyperparameters_to_models(
                hp_params_map, base_models, config=config
            )  # Apply hyperparameters to base models
            verbose_output(
                f"{BackgroundColors.GREEN}Applied hyperparameters from optimization results{Style.RESET_ALL}",
                config=config,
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
            print(
                f"{BackgroundColors.YELLOW}Warning: GA extraction failed for {file_path}: {e}{Style.RESET_ALL}"
            )  # Warn on failure
            ga_features = None  # Normalize to None on failure
        artifacts["ga"] = ga_features  # Store GA features (or None)

        pca_n = None  # Placeholder for PCA components
        try:
            pca_n = extract_principal_component_analysis_features(
                file_path, config=config
            )  # Try extracting PCA n_components
        except Exception as e:  # Guard extraction
            print(
                f"{BackgroundColors.YELLOW}Warning: PCA extraction failed for {file_path}: {e}{Style.RESET_ALL}"
            )  # Warn on failure
            pca_n = None  # Normalize to None
        artifacts["pca"] = pca_n  # Store PCA components (or None)

        rfe_sel = None  # Placeholder for RFE selected features
        try:
            rfe_sel = extract_recursive_feature_elimination_features(
                file_path, config=config
            )  # Try extracting RFE features
        except Exception as e:  # Guard extraction
            print(
                f"{BackgroundColors.YELLOW}Warning: RFE extraction failed for {file_path}: {e}{Style.RESET_ALL}"
            )  # Warn on failure
            rfe_sel = None  # Normalize to None
        artifacts["rfe"] = rfe_sel  # Store RFE selection (or None)

        extra_trees_sel = None  # Placeholder for Extra Trees selected features
        try:  # Attempt Extra Trees artifact extraction
            extra_trees_sel = extract_extra_trees_features(
                file_path, config=config
            )  # Try extracting Extra Trees features
        except Exception as e:  # Handle Extra Trees extraction failures according to enablement
            if (
                config.get("stacking", {}).get("feature_sets_config", {}).get("use_extra_trees", True)
            ):  # Preserve enabled Extra Trees as a required artifact
                raise  # Re-raise enabled Extra Trees artifact errors
            print(
                f"{BackgroundColors.YELLOW}Warning: Extra Trees extraction failed for {file_path}: {e}{Style.RESET_ALL}"
            )  # Warn on disabled-mode extraction failure
            extra_trees_sel = None  # Normalize to None
        artifacts["extra_trees"] = extra_trees_sel  # Store Extra Trees selection (or None)

        hyperparams = None  # Placeholder for hyperparameters mapping
        try:
            if not config.get("stacking", {}).get("hpo_legacy_context"):
                hyperparams = extract_hyperparameter_optimization_results(
                    file_path, config=config
                )  # Try locating HP CSV and parsing
        except Exception as e:  # Guard extraction
            print(
                f"{BackgroundColors.YELLOW}Warning: Hyperparameter extraction failed for {file_path}:"
                f" {e}{Style.RESET_ALL}"
            )  # Warn on failure
            hyperparams = None  # Normalize to None
        artifacts["hyperparams"] = hyperparams  # Store HP mapping (or None)

        augmented = None  # Placeholder for augmented CSV path
        try:
            augmented = find_data_augmentation_file(
                file_path, config=config
            )  # Try locating augmented CSV using config-aware finder
            if augmented:  # If found
                # Also collect PNG image path with same stem if present
                aug_png = Path(augmented).with_suffix(".png")  # Build PNG path by changing suffix
                if aug_png.exists():  # If PNG exists
                    artifacts["augmented_image"] = str(aug_png)  # Store image path
        except Exception as e:  # Guard finder
            print(
                f"{BackgroundColors.YELLOW}Warning: Data augmentation lookup failed for {file_path}:"
                f" {e}{Style.RESET_ALL}"
            )  # Warn on failure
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
    :return: List preserving accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, and elapsed time
        before appended macro and per-class F1.
    """

    return classifier_result_reporting.extract_metrics_from_result(
        result,
        BackgroundColors=BackgroundColors,
        resolve_result_metric_float=resolve_result_metric_float,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def calculate_all_improvements(orig_metrics, merged_metrics):
    """
    Calculates improvement percentages for all metrics comparing original vs merged data.

    :param orig_metrics: Metric list with established first seven positions and appended macro/per-class F1.
    :param merged_metrics: Metric list with established first seven positions and appended macro/per-class F1.
    :return: Dictionary of improvement percentages for each metric
    """

    return classifier_result_reporting.calculate_all_improvements(
        orig_metrics,
        merged_metrics,
        BackgroundColors=BackgroundColors,
        calculate_metric_improvement=calculate_metric_improvement,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def print_model_comparison(feature_set, model_name, orig_metrics, aug_metrics, merged_metrics, improvements):
    """Delegate to :func:`reporting_pipeline.print_model_comparison` with the active runtime."""
    return reporting_pipeline.print_model_comparison(
        feature_set,
        model_name,
        orig_metrics,
        aug_metrics,
        merged_metrics,
        improvements,
        _runtime=sys.modules[__name__],
    )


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
    experiment_mode="original_only",
    augmentation_ratio=None,
):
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

    return classifier_result_reporting.build_comparison_result_entry(
        orig_result,
        feature_set,
        classifier_type,
        model_name,
        data_source,
        metrics,
        improvements,
        n_features_override,
        n_samples_train_override,
        n_samples_test_override,
        experiment_id,
        experiment_mode,
        augmentation_ratio,
        BackgroundColors=BackgroundColors,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        send_exception_via_telegram=send_exception_via_telegram,
        verbose_output=verbose_output,
    )


def generate_ratio_comparison_report(results_original, all_ratio_results, config=None):
    """Delegate to :func:`reporting_pipeline.generate_ratio_comparison_report` with the active runtime."""
    return reporting_pipeline.generate_ratio_comparison_report(
        results_original,
        all_ratio_results,
        config,
        _runtime=sys.modules[__name__],
    )


def load_and_validate_augmented_data(file, df_original_cleaned, config=None, *, include_lstm_metadata=False):
    """
    Locates, loads, preprocesses, and validates augmented data for the given file.

    :param file: Original file path used to locate the augmented counterpart
    :param df_original_cleaned: Cleaned original dataframe for validation reference
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param include_lstm_metadata: Preserve source and row order for sequential classifier windows
    :return: Cleaned augmented dataframe, or None if loading or validation fails
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        augmented_file = find_data_augmentation_file(
            file, config=config
        )  # Look for augmented data file using wgangp.py naming convention

        if augmented_file is None:  # If no augmented file found at expected path
            print(
                f"\n{BackgroundColors.YELLOW}No augmented data found for this file. Skipping augmentation"
                f" comparison.{Style.RESET_ALL}"
            )  # Print warning message about missing augmented file
            return None  # Signal caller that no augmented data is available

        df_augmented = load_augmented_dataset(
            augmented_file, config=config
        )  # Load the augmented dataset using configured augmentation format

        if df_augmented is None:  # If augmented dataset failed to load from disk
            print(
                f"{BackgroundColors.YELLOW}Warning: Failed to load augmented dataset from"
                f" {BackgroundColors.CYAN}{augmented_file}{BackgroundColors.YELLOW}. Skipping.{Style.RESET_ALL}"
            )  # Print warning message about load failure
            return None  # Signal caller that loading failed

        df_augmented_cleaned = preprocess_dataframe(
            df_augmented, remove_zero_variance=True, config=config
        )  # Always remove zero-variance features before augmented testing.

        if not validate_augmented_dataframe(
            df_original_cleaned, df_augmented_cleaned, file
        ):  # Validate augmented data is compatible with original
            return None  # Signal caller that validation failed

        if include_lstm_metadata:
            target_index = len(df_augmented_cleaned.columns) - 1
            df_augmented_cleaned.insert(target_index, LSTM_SOURCE_FILE_COLUMN, str(Path(augmented_file).resolve()))
            df_augmented_cleaned.insert(target_index + 1, LSTM_ROW_ORDER_COLUMN, df_augmented_cleaned.index.to_numpy())
        return df_augmented_cleaned  # Return the cleaned and validated augmented dataframe
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_single_ratio_experiment(
    file,
    df_original_cleaned,
    df_augmented_cleaned,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    base_models,
    hp_params_map,
    ratio,
    ratio_idx,
    total_ratios,
    config=None,
):  # Run one augmented ratio with all enabled feature artifacts
    """Delegate to :func:`dataset_evaluation.run_single_ratio_experiment` with the active runtime."""
    return dataset_evaluation.run_single_ratio_experiment(
        file,
        df_original_cleaned,
        df_augmented_cleaned,
        feature_names,
        ga_selected_features,
        pca_n_components,
        rfe_selected_features,
        extra_trees_selected_features,
        base_models,
        hp_params_map,
        ratio,
        ratio_idx,
        total_ratios,
        config,
        _runtime=sys.modules[__name__],
    )


def process_augmented_data_evaluation(
    file,
    df_original_cleaned,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    base_models,
    hp_params_map,
    results_original,
    config=None,
):  # Run ratio-based augmented evaluation
    """Delegate to :func:`dataset_evaluation.process_augmented_data_evaluation` with the active runtime."""
    return dataset_evaluation.process_augmented_data_evaluation(
        file,
        df_original_cleaned,
        feature_names,
        ga_selected_features,
        pca_n_components,
        rfe_selected_features,
        extra_trees_selected_features,
        base_models,
        hp_params_map,
        results_original,
        config,
        _runtime=sys.modules[__name__],
    )


def save_combined_files_results_to_csv(reference_file, results_list, config=None):
    """
    Save combined files evaluation results to the Feature_Analysis directory.

    :param reference_file: Reference file path for determining output directory
    :param results_list: List of result dictionaries to save
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Path object of the Feature_Analysis directory for reuse
    """

    return classifier_result_reporting.save_combined_files_results_to_csv(
        reference_file,
        results_list,
        config,
        CONFIG=CONFIG,
        resolve_dataset_root_path=resolve_dataset_root_path,
        save_stacking_results=save_stacking_results,
        send_exception_via_telegram=send_exception_via_telegram,
    )


def save_combined_files_augmentation_comparison(
    results_original, all_ratio_results, feature_analysis_dir, config=None, comparison_results=None
):
    """
    Generates a ratio comparison report and saves it to a CSV file in the feature analysis directory.

    :param results_original: Results dictionary from the original-data-only evaluation
    :param all_ratio_results: Dictionary mapping augmentation ratio floats to their evaluation result dicts
    :param feature_analysis_dir: Path object pointing to the Feature_Analysis output directory
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    return classifier_result_reporting.save_combined_files_augmentation_comparison(
        results_original,
        all_ratio_results,
        feature_analysis_dir,
        config,
        comparison_results,
        BackgroundColors=BackgroundColors,
        CONFIG=CONFIG,
        generate_ratio_comparison_report=generate_ratio_comparison_report,
        save_augmentation_comparison_results=save_augmentation_comparison_results,
        send_exception_via_telegram=send_exception_via_telegram,
    )


def run_combined_files_augmentation_ratio_experiment(
    reference_file,
    combined_files_df,
    combined_augmented_df,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    base_models,
    hp_params_map,
    attack_types_list,
    ratio,
    ratio_idx,
    total_steps,
    dataset_name,
    config=None,
):  # Run one combined-files augmented ratio
    """
    Delegate to :func:`combined_orchestration.run_combined_files_augmentation_ratio_experiment` with the active runtime.
    """
    return combined_orchestration.run_combined_files_augmentation_ratio_experiment(
        reference_file,
        combined_files_df,
        combined_augmented_df,
        feature_names,
        ga_selected_features,
        pca_n_components,
        rfe_selected_features,
        extra_trees_selected_features,
        base_models,
        hp_params_map,
        attack_types_list,
        ratio,
        ratio_idx,
        total_steps,
        dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def print_combined_files_augmentation_header(augmentation_ratios):
    """
    Prints the formatted header block announcing ratio-based data augmentation experiments for combined files evaluation
    mode.

    :param augmentation_ratios: List of augmentation ratio floats to be evaluated
    :return: None
    """

    try:
        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.CYAN}{'='*100}{Style.RESET_ALL}"
        )  # Print top separator line for the augmentation experiments section
        print(
            f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}RATIO-BASED DATA AUGMENTATION EXPERIMENTS (Combined Files"
            f" Evaluation){Style.RESET_ALL}"
        )  # Print the section title for ratio-based combined files evaluation augmentation
        print(
            f"{BackgroundColors.GREEN}Ratios to evaluate:"
            f" {BackgroundColors.CYAN}{[f'{int(r*100)}%' for r in augmentation_ratios]}{Style.RESET_ALL}"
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

        augmented_files_list = load_augmented_files_for_combined_evaluation(
            original_files_list, config=config
        )  # Load the list of augmented file paths

        if not augmented_files_list:  # If no augmented files were found
            print(
                f"{BackgroundColors.YELLOW}No augmented files found for combined files evaluation mode. Skipping"
                f" augmentation testing.{Style.RESET_ALL}"
            )  # Print warning about missing augmented files
            return None  # Signal caller to exit early

        combined_augmented_df, augmented_attack_types, augmented_target_col = combine_files_for_combined_evaluation(
            augmented_files_list, config=config
        )  # Combine augmented sources after mandatory zero-variance removal.

        if combined_augmented_df is None:  # If augmented file combination failed
            print(
                f"{BackgroundColors.YELLOW}Failed to combine augmented files for combined files evaluation. Skipping"
                f" augmentation testing.{Style.RESET_ALL}"
            )  # Print warning about combination failure
            return None  # Signal caller to exit early

        return combined_augmented_df  # Return the combined augmented DataFrame for ratio experiments
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def process_combined_files_augmentation_testing(
    reference_file,
    original_files_list,
    combined_files_df,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    base_models,
    hp_params_map,
    attack_types_list,
    results_original,
    augmentation_ratios,
    total_steps,
    feature_analysis_dir,
    dataset_name,
    config=None,
    extra_trees_selected_features=None,
):  # Process combined-files augmentation with every selected-feature artifact available.
    """
    Delegate to :func:`combined_orchestration.process_combined_files_augmentation_testing` with the active runtime.
    """
    return combined_orchestration.process_combined_files_augmentation_testing(
        reference_file,
        original_files_list,
        combined_files_df,
        feature_names,
        ga_selected_features,
        pca_n_components,
        rfe_selected_features,
        base_models,
        hp_params_map,
        attack_types_list,
        results_original,
        augmentation_ratios,
        total_steps,
        feature_analysis_dir,
        dataset_name,
        config,
        extra_trees_selected_features,
        _runtime=sys.modules[__name__],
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
        counts_sorted = counts.sort_values(
            ascending=False
        )  # Sort counts descending to show most frequent classes first
        total_samples = int(counts_sorted.sum())  # Compute total number of samples across all classes
        distribution = [
            (str(label), int(count), (int(count) / total_samples) * 100) for label, count in counts_sorted.items()
        ]  # Build list of (label, count, percentage) tuples
        return distribution  # Return the structured distribution result
    except Exception:  # On exception, propagate for outer handlers to log and notify
        raise


def order_sequential_combined_tasks_by_runtime(
    sort_tasks: List[dict], cache_dict: dict, process_payload: dict
) -> List[tuple]:
    """Reorder classifiers inside canonical feature/HP/ratio groups only."""

    sort_groups: dict[tuple[str, bool, float | None], list[dict]] = {}
    for task in sort_tasks:
        group_key = (task["feature_set"], task["hyperparameters_enabled"], task["augmentation_ratio"])
        sort_groups.setdefault(group_key, []).append(task)
    sort_pending_feature_process_tasks_by_elapsed_time(sort_groups, cache_dict, process_payload)
    return [
        (*group_key, task["classifier_name"])
        for group_key, queue in sort_groups.items()
        for task in sorted(queue, key=lambda item: item["classifier_name"] == "StackingClassifier")
    ]


def order_sequential_tasks_by_metrics(
    evaluation_plan, feature_metadata, sample_count, cache_dict, process_payload, skip_summary
):
    """Rank cache-miss slots in the active run without changing canonical group boundaries."""
    return pending_metric_order.reorder_sequential_plan(
        evaluation_plan,
        feature_metadata,
        sample_count,
        cache_dict,
        process_payload,
        get_current_experiment_run(process_payload["config"]),
        skip_summary["global_ids"],
        skip_summary["canonical_total"],
        build_plan=build_feature_process_plan,
        cache_result=feature_process_cache_result,
        sort_queues=sort_pending_feature_process_tasks,
    )


def sequential_combined_reuse_enabled(config):
    """Keep specialized worker, recovery, cached-rerun and AutoML lifecycles unchanged."""
    stacking_cfg = config.get("stacking", {})
    memory_cfg = stacking_cfg.get("memory_management", {})
    return (
        resolve_boolean_value(memory_cfg.get("reuse_combined_preprocessing", True), True)
        and resolve_boolean_value(memory_cfg.get("spill_full_feature_arrays_after_full_eval", True), True)
        and not any(validate_feature_set_workers(config.get("evaluation", {}).get("feature_set_workers")).values())
        and not stacking_cfg.get("model_recovery", False)
        and not config.get("execution", {}).get("skip_train_if_model_exists", False)
        and not config.get("explainability", {}).get("enabled", False)
        and not stacking_cfg.get("automl_only", False)
        and not stacking_cfg.get("methods", {}).get("automl", True)
        and resolve_cached_rerun_count(config) == 0
    )


def process_combined_files_evaluation(
    original_files_list,
    combined_files_df,
    attack_types_list,
    dataset_name,
    config=None,
    _data_session=None,
    _original_signatures=None,
):
    """Delegate to :func:`combined_orchestration.process_combined_files_evaluation` with the active runtime."""
    _owned_combined_files_df = [combined_files_df]
    del combined_files_df
    return combined_orchestration.process_combined_files_evaluation(
        original_files_list,
        _owned_combined_files_df,
        attack_types_list,
        dataset_name,
        config,
        _data_session,
        _original_signatures,
        _runtime=sys.modules[__name__],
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

        progress_idx = config.get("execution", {}).get(
            "progress_index", None
        )  # Get progress index from config when provided
        progress_total = config.get("execution", {}).get(
            "progress_total", None
        )  # Get progress total from config when provided
        if progress_idx is not None and progress_total is not None:  # If both progress values are present
            verbose_output(
                f"{BackgroundColors.GREEN}Printing file processing header for:"
                f" {BackgroundColors.CYAN}[{progress_idx}/{progress_total}]: {file}{Style.RESET_ALL}",
                config=config,
            )  # Output the verbose message with index
        else:  # If no progress metadata is available
            verbose_output(
                f"{BackgroundColors.GREEN}Printing file processing header for:"
                f" {BackgroundColors.CYAN}{file}{Style.RESET_ALL}",
                config=config,
            )  # Output the verbose message without index

        print(f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}{'='*100}{Style.RESET_ALL}")  # Print separator line
        if progress_idx is not None and progress_total is not None:  # If both progress values are present
            print(
                f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}Processing file [{progress_idx}/{progress_total}]:"
                f" {BackgroundColors.CYAN}{file}{Style.RESET_ALL}"
            )  # Print file being processed with index
        else:  # If no progress metadata is available
            print(
                f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}Processing file:"
                f" {BackgroundColors.CYAN}{file}{Style.RESET_ALL}"
            )  # Print file being processed without index
        print(f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}{'='*100}{Style.RESET_ALL}\n")  # Print separator line
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def process_single_file_evaluation(file, combined_df, combined_file_for_features, config=None):
    """Delegate to :func:`dataset_evaluation.process_single_file_evaluation` with the active runtime."""
    return dataset_evaluation.process_single_file_evaluation(
        file,
        combined_df,
        combined_file_for_features,
        config,
        _runtime=sys.modules[__name__],
    )


def annotate_results_with_combination_flags(
    results_list, feature_selection_enabled, hyperparameters_enabled, data_augmentation_enabled=False
):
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
            row["augmentation_ratio"] = resolve_persisted_augmentation_ratio(
                row.get("experiment_mode", "original_only"), row.get("augmentation_ratio", None)
            )  # Persist explicit baseline or augmented ratio metadata.
            row["feature_selection_enabled"] = resolve_persisted_feature_selection_enabled(
                row.get("feature_set", ""), feature_selection_enabled
            )  # Mark row-level feature selection status.
            row["hyperparameters_enabled"] = hyperparameters_enabled  # Mark hyperparameters status
            row["hyperparameter_mode"] = (
                "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
            )  # Preserve the explicit HP mode in exported rows
            row["data_augmentation_enabled"] = resolve_persisted_data_augmentation_enabled(
                row.get("experiment_mode", "original_only"),
                row.get("augmentation_ratio", None),
                data_augmentation_enabled,
            )  # Mark row-level data augmentation status.
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def list_grid_feature_modes(
    ga_selected_features: Optional[List[Any]],
    pca_n_components: Optional[int],
    rfe_selected_features: Optional[List[Any]],
    extra_trees_selected_features: Optional[List[Any]],
    feature_names: List[Any],
    config: Optional[dict] = None,
) -> List[str]:  # List canonical feature modes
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

    return worker_experiment_planning.list_grid_feature_modes(
        ga_selected_features,
        pca_n_components,
        rfe_selected_features,
        extra_trees_selected_features,
        feature_names,
        config,
        CONFIG=CONFIG,
        sanitize_feature_name=sanitize_feature_name,
    )


def persistent_feature_set_processes_enabled(
    feature_mode_names: List[str], config: Optional[dict] = None
) -> bool:  # Resolve whether the complete grid uses persistent feature-set processes
    """
    Resolve whether persistent feature-set processes are enabled for a complete grid.

    :param feature_mode_names: Ordered runtime feature-set names in the evaluation plan.
    :param config: Runtime configuration dictionary.
    :return: True when every active feature set has exactly one persistent process.
    """

    return worker_experiment_planning.persistent_feature_set_processes_enabled(
        feature_mode_names, config, CONFIG=CONFIG, validate_feature_set_workers=validate_feature_set_workers
    )


def build_feature_process_plan(
    evaluation_plan: List[Tuple[str, bool, Optional[float], str]],
    feature_metadata: dict,
    original_sample_count: int,
    file: str,
    execution_mode_str: str,
    experiment_run: int = 1,
    plan_global_ids: Optional[dict] = None,
    canonical_total: Optional[int] = None,
) -> List[dict]:  # Enrich the authoritative plan with stable global and feature-local identities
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

    return worker_experiment_planning.build_feature_process_plan(
        evaluation_plan,
        feature_metadata,
        original_sample_count,
        file,
        execution_mode_str,
        experiment_run,
        plan_global_ids,
        canonical_total,
        generate_experiment_id=generate_experiment_id,
        validate_experiment_runs=validate_experiment_runs,
    )


def feature_process_cache_result(
    task: dict, cache_dict: Optional[dict], attack_types_combined: Any
) -> Optional[dict]:  # Resolve one shape-compatible cached task result
    """
    Resolve one shape-compatible cached result for a process task.

    :param task: Small feature-process task descriptor.
    :param cache_dict: Resume cache mapping keyed by production identities.
    :param attack_types_combined: Combined attack scope, or None.
    :return: Compatible cached result dictionary, or None.
    """

    return worker_experiment_planning.feature_process_cache_result(
        task,
        cache_dict,
        attack_types_combined,
        build_resume_cache_key=build_resume_cache_key,
        is_lstm_classifier_name=is_lstm_classifier_name,
    )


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

    return resolve_runtime_elapsed_seconds(
        result_entry.get("elapsed_time_s", None)
    )  # Use elapsed_time_s because evaluate_individual_classifier records total fit-to-metrics duration.


def build_previous_run_duration_seconds_by_task(
    csv_path: str,
    tasks: List[dict],
    config: Optional[dict],
    attack_types_combined: Any,
    history_rows: Optional[List[dict]] = None,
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

    return worker_planning_history.build_previous_run_duration_seconds_by_task(
        csv_path,
        tasks,
        config,
        attack_types_combined,
        history_rows,
        CONFIG=CONFIG,
        build_experiment_run_config=build_experiment_run_config,
        discover_cache_artifact_run_numbers=discover_cache_artifact_run_numbers,
        feature_process_cache_result=feature_process_cache_result,
        get_current_experiment_run=get_current_experiment_run,
        load_cache_results=load_cache_results,
        resolve_previous_run_duration_seconds=resolve_previous_run_duration_seconds,
    )


def build_previous_run_duration_labels(
    csv_path: str, tasks: List[dict], config: Optional[dict], attack_types_combined: Any
) -> dict:
    """
    Build previous-run duration labels for planned tasks from authoritative earlier cache runs.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param tasks: Planned task descriptors using production cache identity fields.
    :param config: Runtime configuration dictionary.
    :param attack_types_combined: Combined attack scope, or None.
    :return: Mapping from task global ID to previous duration label.
    """

    return worker_planning_history.build_previous_run_duration_labels(
        csv_path,
        tasks,
        config,
        attack_types_combined,
        build_previous_run_duration_seconds_by_task=build_previous_run_duration_seconds_by_task,
        format_previous_run_duration_label=format_previous_run_duration_label,
    )


def annotate_previous_run_durations(
    tasks: List[dict],
    csv_path: str,
    config: Optional[dict],
    attack_types_combined: Any,
    cache_dict: Optional[dict] = None,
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

    worker_planning_history.annotate_previous_run_durations(
        tasks,
        csv_path,
        config,
        attack_types_combined,
        cache_dict,
        annotate_pending_runtime_estimates=annotate_pending_runtime_estimates,
        build_previous_run_duration_seconds_by_task=build_previous_run_duration_seconds_by_task,
        format_previous_run_duration_label=format_previous_run_duration_label,
    )


def format_eta_pending_run_experiments_label(duration_seconds: Optional[float], unknown_count: int = 0) -> str:
    """
    Format a pending-run historical duration total for progress output.

    :param duration_seconds: Sum of trusted pending experiment durations.
    :param unknown_count: Count of pending experiments without trusted duration.
    :return: Duration label or unavailable.
    """

    return run_eta.format_eta_pending_run_experiments_label(
        duration_seconds, unknown_count, calculate_execution_time=calculate_execution_time
    )


def build_eta_pending_run_experiments_label(tasks: List[dict]) -> str:
    """
    Build the pending-run duration label from already annotated task descriptors.

    :param tasks: Pending task descriptors still belonging to current logical run.
    :return: Duration label or unavailable.
    """

    return run_eta.build_eta_pending_run_experiments_label(
        tasks,
        resolve_pending_task_duration=resolve_pending_task_duration,
        format_eta_pending_run_experiments_label=format_eta_pending_run_experiments_label,
    )


def remove_eta_pending_run_experiment_task(tasks: Optional[List[dict]], global_id: Any) -> None:
    """
    Remove one terminal task from an in-memory pending-run task list.

    :param tasks: Mutable pending task list, or None.
    :param global_id: Global task identity to remove.
    :return: None.
    """

    run_eta.remove_eta_pending_run_experiment_task(tasks, global_id)


def create_eta_pending_run_experiments_state(process_context: Any, pending_tasks: List[dict]) -> dict:
    """
    Create shared pending-run duration state for persistent feature workers.

    :param process_context: Multiprocessing context used by the feature worker coordinator.
    :param pending_tasks: Cache-filtered pending tasks for the current logical run.
    :return: Spawn-safe pending-run duration state.
    """

    return run_eta.create_eta_pending_run_experiments_state(
        process_context, pending_tasks, resolve_pending_task_duration=resolve_pending_task_duration
    )


def resolve_eta_pending_run_experiments_label(state: Optional[dict]) -> str:
    """
    Resolve the current pending-run duration label from shared or absent state.

    :param state: Pending-run duration state, or None.
    :return: Duration label or unavailable.
    """

    return run_eta.resolve_eta_pending_run_experiments_label(
        state, format_eta_pending_run_experiments_label=format_eta_pending_run_experiments_label
    )


def finish_eta_pending_run_experiment(state: Optional[dict], task: dict) -> None:
    """
    Remove one successfully terminal task from pending-run duration state.

    :param state: Pending-run duration state, or None.
    :param task: Task descriptor that has reached terminal persisted or skipped state.
    :return: None.
    """

    run_eta.finish_eta_pending_run_experiment(state, task)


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

    return worker_planning_history.build_feature_process_task_runtime_identity(
        task,
        process_payload,
        include_shape,
        build_resume_cache_key=build_resume_cache_key,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
    )


def build_feature_process_result_runtime_identity(
    result_entry: dict, process_payload: dict, include_shape: bool
) -> Optional[tuple]:
    """
    Build a runtime identity for one recovered cache result.

    :param result_entry: Deserialized cache result entry.
    :param process_payload: Small shared process payload.
    :param include_shape: Whether to include feature and sample-shape metadata.
    :return: Hashable runtime identity tuple, or None when required metadata is unavailable.
    """

    return worker_planning_history.build_feature_process_result_runtime_identity(
        result_entry,
        process_payload,
        include_shape,
        build_resume_cache_key=build_resume_cache_key,
        resolve_boolean_value=resolve_boolean_value,
        safe_load_json=safe_load_json,
    )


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
    return (
        resolve_runtime_elapsed_seconds(task.get("previous_run_duration_seconds"))
        or resolve_runtime_elapsed_seconds(task.get("eta_runtime_estimate_s"))
        or resolve_runtime_elapsed_seconds(task.get("pending_elapsed_time_estimate_s"))
    )


def estimate_feature_process_task_elapsed_seconds(
    task: dict, cache_dict: dict, process_payload: dict
) -> Optional[float]:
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


def sort_pending_feature_process_tasks_by_elapsed_time(
    pending_by_feature: dict, cache_dict: dict, process_payload: dict
) -> None:
    """
    Sort pending process queues by historical elapsed time within comparable groups.

    :param pending_by_feature: Pending tasks keyed by feature set.
    :param cache_dict: Validated production resume cache.
    :param process_payload: Small shared process payload.
    :return: None.
    """

    worker_planning_history.sort_pending_feature_process_tasks_by_elapsed_time(
        pending_by_feature,
        cache_dict,
        process_payload,
        build_pending_runtime_estimate_index=build_pending_runtime_estimate_index,
        calculate_execution_time=calculate_execution_time,
        resolve_boolean_value=resolve_boolean_value,
        resolve_pending_runtime_estimate=resolve_pending_runtime_estimate,
    )


def sort_pending_feature_process_tasks(pending_by_feature: dict, cache_dict: dict, process_payload: dict) -> None:
    """Dispatch opt-in metric ordering or the unchanged legacy elapsed-time policy."""
    config = process_payload.get("config", {})
    policy = pending_sort.resolve_policy(config)
    if policy.enabled and not resolve_cached_rerun_count(config):
        pending_metric_order.sort_pending_queues(
            pending_by_feature,
            cache_dict or {},
            process_payload,
            get_current_experiment_run(config),
            policy,
            task_identity=build_feature_process_task_runtime_identity,
            result_identity=build_feature_process_result_runtime_identity,
            parse_run=parse_persisted_experiment_run_value,
            is_lstm=is_lstm_classifier_name,
        )
    else:
        sort_pending_feature_process_tasks_by_elapsed_time(pending_by_feature, cache_dict, process_payload)


def build_feature_process_artifact_context(
    task: dict, process_payload: dict, model_prototype: Any
) -> dict:  # Build the unchanged original-model artifact identity from small metadata
    """
    Build an original-trained model artifact context for a process task.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_prototype: Unfitted estimator prototype with effective parameters.
    :return: Deterministic production model artifact context.
    """

    return worker_experiment_planning.build_feature_process_artifact_context(
        task,
        process_payload,
        model_prototype,
        build_stacking_model_artifact_context=build_stacking_model_artifact_context,
        hpo_compatible_pca=hpo_compatible_pca,
    )


def feature_process_model_artifact_valid(
    task: dict, process_payload: dict, model_prototype: Any
) -> bool:  # Validate a required original-trained model pair without loading it
    """
    Validate an original-trained model artifact required by an augmented task.

    :param task: Original-only feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_prototype: Unfitted estimator prototype with effective parameters.
    :return: True when the exact synchronized model and metadata pair is valid.
    """

    return worker_experiment_planning.feature_process_model_artifact_valid(
        task,
        process_payload,
        model_prototype,
        build_feature_process_artifact_context=build_feature_process_artifact_context,
        build_filename_safe_dataset_identity=build_filename_safe_dataset_identity,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_stacking_model_artifact_paths=resolve_stacking_model_artifact_paths,
        stacking_model_artifact_pair_is_valid=stacking_model_artifact_pair_is_valid,
    )


def build_feature_process_model_maps(
    config: dict, optimized_params: dict
) -> dict:  # Rebuild estimator prototypes inside one clean spawned interpreter
    """
    Build default and optimized estimator prototype mappings.

    :param config: Runtime configuration dictionary.
    :param optimized_params: Applied optimized parameter mapping by classifier name.
    :return: Mapping keyed by hyperparameter mode boolean.
    """

    return worker_experiment_planning.build_feature_process_model_maps(config, optimized_params, get_models=get_models)


def partition_feature_process_tasks(
    tasks: List[dict], cache_dict: dict, process_payload: dict, model_maps: dict
) -> Tuple[dict, dict]:  # Mark every task cached or pending before process startup
    """
    Partition process tasks by feature set after complete cache classification.

    :param tasks: Complete ordered task descriptor list.
    :param cache_dict: Validated production resume cache.
    :param process_payload: Small shared worker payload.
    :param model_maps: Coordinator estimator prototypes keyed by hyperparameter mode.
    :return: Tuple of cached result mapping and pending tasks partitioned by feature set.
    """

    cache_identity.bind_task_models(tasks, model_maps, serialize_effective_estimator_parameters)
    return runtime_planning.partition_feature_process_tasks(
        tasks,
        cache_dict,
        process_payload,
        model_maps,
        feature_process_cache_result=feature_process_cache_result,
        sort_pending_feature_process_tasks_by_elapsed_time=sort_pending_feature_process_tasks,
    )


def partition_evaluation_plan_by_cache(
    tasks: List[dict], cache_dict: dict, feature_mode_names: List[str], attack_types_combined: Any
) -> Tuple[dict, dict]:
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


def create_feature_process_temp_directory(
    file: str, config: Optional[dict] = None
) -> str:  # Create one ownership-bearing memmap directory for the current process
    """
    Create an ownership-bearing feature-process memmap directory.

    :param file: Dataset file or directory identity.
    :param config: Runtime configuration dictionary.
    :return: Absolute path to the created temporary directory.
    """

    base_directory = resolve_feature_source_spill_base_directory(
        file, config=config
    )  # Resolve the existing dataset-local array cache root
    host_identity = hashlib.sha256(platform.node().encode("utf-8")).hexdigest()[
        :12
    ]  # Identify the host owning this temporary directory
    process_create_time = int(
        psutil.Process(os.getpid()).create_time() * 1000000
    )  # Pair PID with process birth time for stale-directory safety
    temp_dir = str(
        Path(
            tempfile.mkdtemp(
                prefix=f"FeatureSource_{host_identity}_{os.getpid()}_{process_create_time}_", dir=str(base_directory)
            )
        ).resolve()
    )  # Create a collision-resistant ownership-bearing directory
    FEATURE_SOURCE_TEMP_DIRS.add(temp_dir)  # Track the exact directory for process-local final cleanup
    return temp_dir  # Return the created directory path


def persist_feature_process_array(
    array: Any, temp_dir: str, name: str, chunk_rows: int = 100000
) -> dict:  # Persist one array to a coordinator- or worker-owned memmap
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
        raise ValueError(
            f"Feature-process array {name} must be one- or two-dimensional, got {source.shape}"
        )  # Reject unsupported array shapes
    file_path = os.path.join(temp_dir, f"{name}_{uuid.uuid4().hex}.dat")  # Build a collision-resistant backing path
    destination = np.memmap(
        file_path, dtype=source.dtype, mode="w+", shape=source.shape, order="C"
    )  # Allocate the exact disk-backed representation
    try:  # Flush and close every created mapping after bounded persistence
        row_count = int(source.shape[0])  # Resolve the first-axis extent for bounded writes
        effective_chunk_rows = max(1, int(chunk_rows))  # Normalize the configured bounded write size
        for start in range(0, row_count, effective_chunk_rows):  # Copy source values in bounded row slices
            end = min(start + effective_chunk_rows, row_count)  # Resolve the current bounded slice end
            destination[start:end] = source[start:end]  # Preserve exact values, dtype, and ordering in the backing file
        destination.flush()  # Publish every backing byte before descriptor handoff
    finally:  # Close the creating mapping before another process reopens it
        close_feature_source_memmap(destination, name)  # Release the creating process's file mapping
    return {
        "path": file_path,
        "shape": list(source.shape),
        "dtype": str(source.dtype),
        "order": "C",
    }  # Return only small cross-process metadata


def open_feature_process_array(descriptor: dict) -> np.memmap:  # Reopen one shared memmap as a read-only array
    """
    Reopen a feature-process memmap from its small descriptor.

    :param descriptor: Memmap path, shape, dtype, and order metadata.
    :return: Read-only NumPy memmap.
    """

    return np.memmap(
        descriptor["path"],
        dtype=np.dtype(descriptor["dtype"]),
        mode="r",
        shape=tuple(descriptor["shape"]),
        order=descriptor.get("order", "C"),
    )  # Reopen shared bytes without ordinary Python object sharing


def cleanup_feature_process_directory(
    temp_dir: Optional[str], arrays: Optional[List[Any]] = None
) -> None:  # Close owned mappings before removing one exact temporary directory
    """
    Close memmaps and remove one exact feature-process temporary directory.

    :param temp_dir: Exact process-owned temporary directory path.
    :param arrays: Optional open memmaps owned by the current process.
    :return: None.
    """

    for index, array in enumerate(arrays or []):  # Release every current-process mapping before filesystem cleanup
        close_feature_source_memmap(
            array, f"feature_process_array_{index}"
        )  # Close one exact mapping without affecting other processes
    gc.collect()  # Reclaim released mapping wrappers before directory removal
    if temp_dir and os.path.isdir(temp_dir):  # Remove only the exact ownership-bearing directory supplied by the caller
        shutil.rmtree(temp_dir)  # Delete backing files after every using process has exited or closed them
    if temp_dir and not os.path.exists(temp_dir):  # Clear tracking only after confirmed removal
        FEATURE_SOURCE_TEMP_DIRS.discard(
            str(Path(temp_dir).resolve())
        )  # Remove the exact process-local ownership record


def create_feature_process_shared_resources(
    original_df: pd.DataFrame, file: str, config: dict
) -> dict:  # Split and persist original arrays once for read-only spawned-process reopening
    """Delegate to :func:`worker_lifecycle.create_feature_process_shared_resources` with the active runtime."""
    return worker_lifecycle.create_feature_process_shared_resources(
        original_df,
        file,
        config,
        _runtime=sys.modules[__name__],
    )


def materialize_feature_process_subset(
    source: np.memmap, indices: List[int], temp_dir: str, name: str, chunk_rows: int
) -> np.memmap:  # Materialize selected columns directly into a worker-owned memmap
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
    output_path = os.path.join(
        temp_dir, f"{name}_{uuid.uuid4().hex}.dat"
    )  # Build a collision-resistant worker-owned path
    destination = np.memmap(
        output_path, dtype=source.dtype, mode="w+", shape=output_shape, order="C"
    )  # Allocate the selected matrix directly on disk
    try:  # Flush and close a complete selected matrix before read-only reopening
        selected_indices = np.asarray(indices, dtype=np.intp)  # Build the small ordered column index vector once
        effective_chunk_rows = max(1, int(chunk_rows))  # Normalize bounded row materialization
        for start in range(0, output_shape[0], effective_chunk_rows):  # Select columns in bounded row slices
            end = min(start + effective_chunk_rows, output_shape[0])  # Resolve the current bounded slice end
            destination[start:end] = np.take(
                source[start:end], selected_indices, axis=1
            )  # Preserve exact feature values and order with bounded temporary memory
        destination.flush()  # Publish the complete selected matrix before reopening
    finally:  # Release the writeable creating mapping
        close_feature_source_memmap(destination, name)  # Close the worker's creating file mapping
    return np.memmap(
        output_path, dtype=source.dtype, mode="r", shape=output_shape, order="C"
    )  # Reopen the completed selected matrix read-only


def prepare_feature_process_original_resources(
    process_payload: dict,
) -> dict:  # Open shared sources and prepare only this worker's feature representation
    """Delegate to :func:`worker_lifecycle.prepare_feature_process_original_resources` with the active runtime."""
    return worker_lifecycle.prepare_feature_process_original_resources(
        process_payload,
        _runtime=sys.modules[__name__],
    )


def cleanup_feature_process_original_resources(
    resources: Optional[dict],
) -> None:  # Release one worker's original-data mappings and owned backing files
    """Delegate to :func:`worker_lifecycle.cleanup_feature_process_original_resources` with the active runtime."""
    return worker_lifecycle.cleanup_feature_process_original_resources(
        resources,
        _runtime=sys.modules[__name__],
    )


def load_feature_process_ratio_frame_data(
    process_payload: dict, ratio: float
) -> dict:  # Load the complete synthetic candidate population into a worker-local frame
    """
    Load the complete cleaned synthetic candidate population for one augmentation ratio into a worker-local frame.

    :param process_payload: Small feature-set worker payload.
    :param ratio: Augmentation ratio required by the next combination.
    :return: Raw feature, raw label, and encoded label views plus owning DataFrame.
    """

    return synthetic_inputs.load_feature_process_ratio_frame_data(
        process_payload,
        ratio,
        encode_known_synthetic_labels=encode_known_synthetic_labels,
        load_augmented_dataset=load_augmented_dataset,
        preprocess_dataframe=preprocess_dataframe,
        sample_combined_files_by_ratio=sample_combined_files_by_ratio,
    )


def load_shared_feature_process_ratio_data(
    process_payload: dict, ratio: float
) -> dict:  # Lazily create or reopen one coordinator-owned augmentation ratio memmap pair
    """Delegate to :func:`worker_lifecycle.load_shared_feature_process_ratio_data` with the active runtime."""
    return worker_lifecycle.load_shared_feature_process_ratio_data(
        process_payload,
        ratio,
        _runtime=sys.modules[__name__],
    )


def load_feature_process_ratio_data(
    process_payload: dict, ratio: float
) -> dict:  # Load only one required augmentation ratio through shared or local resources
    """
    Load one required augmentation ratio for a feature-set worker.

    :param process_payload: Small feature-set worker payload.
    :param ratio: Augmentation ratio required by the next combination.
    :return: Ratio-specific feature and label resources.
    """

    if process_payload.get(
        "augmentation_shared_directory"
    ):  # Reuse one coordinator-owned ratio pair across persistent feature processes
        return load_shared_feature_process_ratio_data(
            process_payload, ratio
        )  # Avoid complete augmented-source duplication between workers
    return load_feature_process_ratio_frame_data(
        process_payload, ratio
    )  # Preserve local loading for focused and sequential-compatible callers


def cleanup_feature_process_ratio_data(
    ratio_data: Optional[dict],
) -> None:  # Release one worker's current augmentation ratio resources
    """Delegate to :func:`worker_lifecycle.cleanup_feature_process_ratio_data` with the active runtime."""
    return worker_lifecycle.cleanup_feature_process_ratio_data(
        ratio_data,
        _runtime=sys.modules[__name__],
    )


def build_feature_process_augmented_training_data(
    task: dict, process_payload: dict, resources: dict, ratio_data: dict
) -> dict:
    """
    Delegate to :func:`experiment_transaction.build_feature_process_augmented_training_data` using the active domain
    dependencies.
    """
    return experiment_transaction.build_feature_process_augmented_training_data(
        task,
        process_payload,
        resources,
        ratio_data,
        _runtime=sys.modules[__name__],
    )


def cleanup_feature_process_augmented_training_data(training_data: Optional[dict]) -> None:
    """
    Delegate to :func:`experiment_transaction.cleanup_feature_process_augmented_training_data` using the active domain
    dependencies.
    """
    return experiment_transaction.cleanup_feature_process_augmented_training_data(
        training_data,
        _runtime=sys.modules[__name__],
    )


def create_feature_process_status(
    process_context: Any, tasks: List[dict], pending_by_feature: dict
) -> dict:  # Create synchronized global and feature-local runtime counters
    """
    Create process-safe status counters from one authoritative task plan.

    :param process_context: Multiprocessing context used to create workers.
    :param tasks: Complete ordered task descriptors from the evaluation plan.
    :param pending_by_feature: Cache-filtered task queues by feature set.
    :return: Shared status mapping with one lock and compact counter arrays.
    """

    return worker_status.create_feature_process_status(process_context, tasks, pending_by_feature)


def read_feature_process_status(
    status_state: dict,
) -> dict:  # Read one consistent global and feature-local status snapshot
    """
    Read synchronized feature-process status counters.

    :param status_state: Shared status mapping created by create_feature_process_status.
    :return: Plain dictionary containing consistent global and feature-local counters.
    """

    return worker_status.read_feature_process_status(
        status_state,
        FEATURE_PROCESS_STATUS_INDEX=FEATURE_PROCESS_STATUS_INDEX,
    )


def transition_feature_process_status(
    status_state: dict, task: dict, event: str
) -> dict:  # Apply one atomic task lifecycle transition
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


def reconcile_feature_process_status_after_failure(
    status_state: dict, failing_feature: Optional[str]
) -> dict:  # Reconcile interrupted running tasks after every worker exits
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


def format_feature_process_progress(
    task: dict, status_state: dict, pid: Optional[int] = None
) -> str:  # Format one durable process-safe combination progress prefix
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


def initialize_feature_process_logger(
    config: dict,
) -> None:  # Initialize one spawned worker logger in append-only process-safe mode
    """
    Initialize logging and global configuration inside one spawned worker.

    :param config: Runtime configuration dictionary.
    :return: None.
    """

    global CONFIG, logger  # Assign process-local runtime globals used by existing evaluation functions
    CONFIG = config  # Store the small spawned configuration snapshot
    logs_dir = config.get("paths", {}).get("logs_dir", "./Logs")  # Resolve the existing stacking log directory
    log_path = runtime_logging.prepare_log_path(logs_dir, Path(__file__).stem, os)
    logger = Logger(
        str(log_path), clean=False, timestamp_timezone=SAO_PAULO_TIMEZONE_NAME
    )  # Open timestamped append mode so no child can truncate coordinator logs
    runtime_logging.redirect_streams(logger, sys)


def configure_feature_process_parent_death(
    coordinator_pid: int,
) -> None:  # Terminate Linux feature workers when their coordinator exits
    """
    Configure one Linux feature worker to terminate when its coordinator exits.

    :param coordinator_pid: Expected coordinator process identifier.
    :return: None.
    """

    if sys.platform != "linux":  # Preserve existing spawn behavior on platforms without Linux prctl
        return  # Leave non-Linux lifecycle ownership with the coordinator
    libc = ctypes.CDLL(None, use_errno=True)  # Load the current process C runtime without another dependency
    prctl = libc.prctl  # Resolve the Linux process-control function
    prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]  # Declare the fixed Linux prctl argument layout
    prctl.restype = ctypes.c_int  # Declare the integer Linux prctl result
    if prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # Arm PR_SET_PDEATHSIG before opening shared files or locks
        error_number = ctypes.get_errno()  # Read the preserved C error number immediately
        raise OSError(error_number, os.strerror(error_number))  # Surface parent-death setup failure to the coordinator
    if os.getppid() != int(coordinator_pid):  # Detect coordinator death during spawn before prctl became active
        raise RuntimeError(
            f"Feature worker coordinator exited before startup: {coordinator_pid}"
        )  # Prevent an already orphaned worker from entering the task queue


def log_feature_process_combination(
    task: dict, status_state: dict, message: str
) -> None:  # Emit one complete combination lifecycle record
    """
    Emit one feature-process combination lifecycle record.

    :param task: Small feature-process task descriptor.
    :param status_state: Shared process-safe global and feature-local counters.
    :param message: Lifecycle message appended to combination metadata.
    :return: None.
    """

    noisy_messages = {
        "Final cache verification started",
        "Original memmap data loading started",
        "Original memmap data loading completed",
        "Fit started",
        "Augmentation ratio data loading started",
    }  # Define preparation-only records hidden from normal output.
    if message in noisy_messages or str(message).startswith(
        "Augmentation ratio data loading completed"
    ):  # Suppress preparation chatter without changing task state.
        return  # Keep normal output focused on active ETA, completion, cache, and failure records.
    ratio_label = (
        "None" if task["augmentation_ratio"] is None else f"{float(task['augmentation_ratio']):.2f}"
    )  # Format the active augmentation ratio
    hp_label = (
        "Optimized Hyperparameters" if task["hyperparameters_enabled"] else "Default Hyperparameters"
    )  # Resolve the active hyperparameter mode
    testing_label = "Original held-out"  # Preserve held-out original testing semantics for every experiment.
    prefix = format_feature_process_progress(task, status_state)  # Build complete dynamic status and process identity
    print(
        f"{prefix} Run={task['experiment_run']} | Feature Set={task['feature_set']} |"
        f" Classifier={task['classifier_name']} | Hyperparameters={hp_label} | Testing={testing_label} | Training"
        f" Augmentation Ratio={ratio_label} | {message}"
    )  # Write one complete durable process record
    sys.stdout.flush()  # Flush every lifecycle record for detached SSH observability


def evaluate_feature_process_original_task(
    task: dict,
    process_payload: dict,
    resources: dict,
    model_prototype: Any,
    cache_dict: dict,
    status_state: dict,
    status_queue: Any,
) -> Tuple[dict, Any, Any, Any]:  # Fit, persist, and retain exact labels until coordinator new-best decision.
    """Delegate to :func:`classifier_execution.evaluate_feature_process_original_task` with the active runtime."""
    return classifier_execution.evaluate_feature_process_original_task(
        task,
        process_payload,
        resources,
        model_prototype,
        cache_dict,
        status_state,
        status_queue,
        _runtime=sys.modules[__name__],
    )


def evaluate_feature_process_augmented_training_task(
    task: dict,
    process_payload: dict,
    resources: dict,
    ratio_data: dict,
    model_prototype: Any,
    cache_dict: dict,
    status_state: dict,
    status_queue: Any,
) -> Tuple[dict, Any, Any, Any]:
    """
    Delegate to :func:`classifier_execution.evaluate_feature_process_augmented_training_task` with the active runtime.
    """
    return classifier_execution.evaluate_feature_process_augmented_training_task(
        task,
        process_payload,
        resources,
        ratio_data,
        model_prototype,
        cache_dict,
        status_state,
        status_queue,
        _runtime=sys.modules[__name__],
    )


def ensure_feature_process_original_model_artifact(
    task: dict, process_payload: dict, model_prototype: Any, status_state: dict, status_queue: Any
) -> None:
    """
    Delegate to :func:`experiment_transaction.ensure_feature_process_original_model_artifact` using the active domain
    dependencies.
    """
    return experiment_transaction.ensure_feature_process_original_model_artifact(
        task,
        process_payload,
        model_prototype,
        status_state,
        status_queue,
        _runtime=sys.modules[__name__],
    )


def predict_feature_process_augmented_lstm(
    task: dict,
    process_payload: dict,
    ratio_data: dict,
    artifact_bundle: dict,
    y_encoded: np.ndarray,
    prediction_rows: int,
    model_feature_indices: Optional[List[int]],
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Delegate to :func:`experiment_transaction.predict_feature_process_augmented_lstm` using the active domain
    dependencies.
    """
    return experiment_transaction.predict_feature_process_augmented_lstm(
        task,
        process_payload,
        ratio_data,
        artifact_bundle,
        y_encoded,
        prediction_rows,
        model_feature_indices,
        _runtime=sys.modules[__name__],
    )


def evaluate_feature_process_augmented_task(
    task: dict, process_payload: dict, ratio_data: dict, model_prototype: Any, cache_dict: dict, status_state: dict
) -> Tuple[dict, Any, Any, Any]:  # Evaluate, persist, and retain exact labels until coordinator new-best decision.
    """Delegate to :func:`classifier_execution.evaluate_feature_process_augmented_task` with the active runtime."""
    return classifier_execution.evaluate_feature_process_augmented_task(
        task,
        process_payload,
        ratio_data,
        model_prototype,
        cache_dict,
        status_state,
        _runtime=sys.modules[__name__],
    )


def reload_feature_process_task_cache(
    task: dict, process_payload: dict, model_prototype: Any
) -> Tuple[Optional[dict], dict]:  # Perform final cache validation immediately before data loading or fitting
    """
    Delegate to :func:`experiment_transaction.reload_feature_process_task_cache` using the active domain dependencies.
    """
    return experiment_transaction.reload_feature_process_task_cache(
        task,
        process_payload,
        model_prototype,
        _runtime=sys.modules[__name__],
    )


def acquire_feature_process_combination_lock(
    task: dict, process_payload: dict
) -> Any:  # Serialize one complete combination across independent coordinators
    """
    Delegate to :func:`experiment_transaction.acquire_feature_process_combination_lock` using the active domain
    dependencies.
    """
    return experiment_transaction.acquire_feature_process_combination_lock(
        task,
        process_payload,
        _runtime=sys.modules[__name__],
    )


def publish_feature_process_result_event(
    task: dict, process_payload: dict, result_entry: dict, event: str, status_queue: Any
) -> None:  # Publish one persisted result without blocking feature-queue progress
    """
    Delegate to :func:`experiment_transaction.publish_feature_process_result_event` using the active domain
    dependencies.
    """
    return experiment_transaction.publish_feature_process_result_event(
        task,
        process_payload,
        result_entry,
        event,
        status_queue,
        _runtime=sys.modules[__name__],
    )


def build_feature_process_task_status_fields(
    task: Optional[dict],
) -> dict:  # Copy authoritative task fields for lifecycle events.
    """
    Copy authoritative task fields for lifecycle events.

    :param task: Small feature-process task descriptor.
    :return: Small scalar combination metadata mapping.
    """

    return worker_events.build_feature_process_task_status_fields(task)


def sanitize_process_title_fragment(value: Any) -> str:  # Normalize one process-title suffix fragment.
    """
    Normalize one process-title suffix fragment.

    :param value: Raw fragment candidate.
    :return: Compact process-title-safe fragment.
    """

    compact_value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip(
        "_"
    )  # Keep only process-title-safe characters and collapse separators.
    return compact_value[:48]  # Keep suffix fragments short enough for htop readability.


def build_feature_worker_process_name(
    runtime_process_name: Optional[str], feature_set: Any, worker_index: Any
) -> Optional[str]:  # Build one stable idle feature-worker process title.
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


def build_feature_task_process_name(
    runtime_process_name: Optional[str], task: Optional[dict]
) -> Optional[str]:  # Build one active-combination process title for htop.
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
    runnable_workers = sum(
        1
        for feature_name in process_payload.get("feature_mode_names", [])
        if snapshot["features"].get(feature_name, {}).get("pending", 0)
        or snapshot["features"].get(feature_name, {}).get("running", 0)
    )
    return {"active_workers": snapshot["global"]["running"], "runnable_workers": runnable_workers}


def publish_feature_process_training_start_event(
    task: dict, process_payload: dict, status_queue: Any, status_state: dict
) -> None:
    """
    Publish one classifier training-start event before expensive fitting begins.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the active feature-set identity.
    :param status_queue: Multiprocessing lifecycle queue.
    :return: None.
    """

    worker_events.publish_feature_process_training_start_event(
        task,
        process_payload,
        status_queue,
        status_state,
        build_feature_process_active_worker_status=build_feature_process_active_worker_status,
        build_feature_process_task_status_fields=build_feature_process_task_status_fields,
        resolve_eta_pending_run_experiments_label=resolve_eta_pending_run_experiments_label,
    )


def publish_feature_process_training_eta_event(
    task: dict,
    process_payload: dict,
    status_queue: Any,
    eta_label: str,
    eta_seconds: Optional[float],
    status_state: dict,
) -> None:  # Publish one classifier training-ETA event
    """
    Publish one classifier training-ETA event after the progress reporter emits ETA.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the active feature-set identity.
    :param status_queue: Multiprocessing lifecycle queue.
    :param eta_label: Factual ETA label emitted by the training progress reporter.
    :return: None.
    """

    worker_events.publish_feature_process_training_eta_event(
        task,
        process_payload,
        status_queue,
        eta_label,
        eta_seconds,
        status_state,
        build_feature_process_active_worker_status=build_feature_process_active_worker_status,
        build_feature_process_task_status_fields=build_feature_process_task_status_fields,
        format_estimated_finish_time_suffix=format_estimated_finish_time_suffix,
    )


def await_feature_process_notification_acknowledgement(task: dict, process_payload: dict) -> None:
    """
    Wait for coordinator notification handling before classifier fit begins.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the acknowledgement value.
    :return: None.
    """

    acknowledgement = process_payload.get(
        "notification_acknowledgement"
    )  # Resolve shared coordinator acknowledgement when present.
    if acknowledgement is None:  # Preserve focused tests and alternate process targets without acknowledgement wiring.
        return  # Continue without blocking outside production coordinator ownership.
    while int(acknowledgement.value) < int(task["global_id"]):  # Wait until coordinator handles this start event.
        time.sleep(0.01)  # Poll tiny shared state without extra threads or dependencies.


def await_feature_process_new_best_decision(
    task: dict, process_payload: dict
) -> bool:  # Wait for coordinator's authoritative strict-F1 comparison outcome.
    """
    Wait for the coordinator new-best decision for one persisted worker result.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the shared decision value.
    :return: True when this task established a new best result.
    """

    return worker_events.await_feature_process_new_best_decision(task, process_payload, time=time)


def feature_process_active_cancel_supported(task: dict) -> bool:
    """
    Delegate to :func:`runtime_recovery.feature_process_active_cancel_supported` using the active domain dependencies.
    """
    return runtime_recovery.feature_process_active_cancel_supported(
        task,
        _runtime=sys.modules[__name__],
    )


def resolve_runtime_skip_command_target(command: Any, execution_id: str) -> Tuple[Optional[dict], str]:
    """Delegate to :func:`runtime_recovery.resolve_runtime_skip_command_target` using the active domain dependencies."""
    return runtime_recovery.resolve_runtime_skip_command_target(
        command,
        execution_id,
        registry=RUNTIME_COMBINATION_REGISTRY,
    )


def handle_feature_process_runtime_skip_message(
    message: dict, execution_id: str, skip_state: dict, active_cancel_global_ids: Optional[set] = None
) -> None:
    """
    Delegate to :func:`runtime_recovery.handle_feature_process_runtime_skip_message` using the active domain
    dependencies.
    """
    return runtime_recovery.handle_feature_process_runtime_skip_message(
        message,
        execution_id,
        skip_state,
        active_cancel_global_ids,
        _runtime=sys.modules[__name__],
    )


def drain_feature_process_runtime_skip_messages(
    execution_id: str, skip_state: dict, active_cancel_global_ids: Optional[set] = None
) -> None:
    """
    Delegate to :func:`runtime_recovery.drain_feature_process_runtime_skip_messages` using the active domain
    dependencies.
    """
    return runtime_recovery.drain_feature_process_runtime_skip_messages(
        execution_id,
        skip_state,
        active_cancel_global_ids,
        _runtime=sys.modules[__name__],
    )


def process_feature_process_task(
    task: dict, process_payload: dict, model_maps: dict, resource_state: dict, status_queue: Any, status_state: dict
) -> None:  # Process one matrix-free task under a complete combination reservation
    """Delegate to :func:`experiment_transaction.process_feature_process_task` using the active domain dependencies."""
    return experiment_transaction.process_feature_process_task(
        task,
        process_payload,
        model_maps,
        resource_state,
        status_queue,
        status_state,
        _runtime=sys.modules[__name__],
    )


def run_feature_set_process_worker(
    process_payload: dict, status_queue: Any, status_state: dict
) -> None:  # Run one persistent spawned feature-set queue sequentially
    """Delegate to :func:`worker_lifecycle.run_feature_set_process_worker` with the active runtime."""
    return worker_lifecycle.run_feature_set_process_worker(
        process_payload,
        status_queue,
        status_state,
        _runtime=sys.modules[__name__],
    )


def validate_feature_process_payload(
    value: Any, path: str = "payload"
) -> None:  # Reject full matrices, frames, labels, or estimators from process payloads
    """
    Validate that a spawned process payload contains only small metadata.

    :param value: Payload value or nested container to validate.
    :param path: Diagnostic path for a rejected nested value.
    :return: None.
    """

    if isinstance(
        value, (np.ndarray, np.memmap, pd.DataFrame, pd.Series)
    ):  # Reject every full in-memory data representation explicitly
        raise TypeError(
            f"Feature-process payload contains forbidden matrix data at {path}: {type(value).__name__}"
        )  # Prevent accidental matrix pickling
    if hasattr(value, "fit") and hasattr(value, "get_params"):  # Reject estimator objects from spawned payloads
        raise TypeError(
            f"Feature-process payload contains forbidden estimator data at {path}: {type(value).__name__}"
        )  # Require worker-local estimator reconstruction
    if isinstance(value, dict):  # Traverse small metadata mappings recursively
        for key, nested_value in value.items():  # Validate every mapping value
            validate_feature_process_payload(nested_value, f"{path}.{key}")  # Preserve the exact diagnostic path
    elif isinstance(value, (list, tuple)):  # Traverse small metadata sequences recursively
        for index, nested_value in enumerate(value):  # Validate every sequence value
            validate_feature_process_payload(nested_value, f"{path}[{index}]")  # Preserve the exact diagnostic path


def log_feature_process_tree(
    process_records: List[dict],
) -> dict:  # Log feature workers separately from auxiliary OS children
    """Delegate to :func:`worker_lifecycle.log_feature_process_tree` with the active runtime."""
    return worker_lifecycle.log_feature_process_tree(
        process_records,
        _runtime=sys.modules[__name__],
    )


def resolve_feature_process_worker_capacity(
    pending_by_feature: dict, process_payload: dict
) -> dict:  # Resolve safe simultaneous matrix-heavy worker capacity
    """Delegate to :func:`worker_lifecycle.resolve_feature_process_worker_capacity` with the active runtime."""
    return worker_lifecycle.resolve_feature_process_worker_capacity(
        pending_by_feature,
        process_payload,
        _runtime=sys.modules[__name__],
    )


def create_dynamic_feature_capacity_control(process_context: Any, capacity_decision: dict) -> dict:
    """Create shared dynamic capacity state for RAM-aware worker admission."""

    lock = process_context.RLock()
    return {
        "lock": lock,
        "condition": process_context.Condition(lock),
        "active_workers": process_context.Value("q", 0, lock=False),
        "reserve_bytes": int(capacity_decision["reserve_bytes"]),
        "pending_worker_count": int(capacity_decision["pending_worker_count"]),
        "largest_worker_bytes": int(capacity_decision["largest_worker_bytes"]),
        "hard_worker_cap": capacity_decision.get("hard_worker_cap"),
    }


def resolve_dynamic_feature_capacity_limit(capacity_control: dict) -> dict:
    """Recalculate safe worker admission from current RAM."""

    return worker_admission.resolve_dynamic_feature_capacity_limit(capacity_control, psutil=psutil)


def acquire_dynamic_feature_capacity(
    capacity_control: dict, feature_set: str, worker_index: int, phase_ratio: Any
) -> None:
    """Wait until current RAM permits another matrix-heavy worker."""

    worker_admission.acquire_dynamic_feature_capacity(
        capacity_control,
        feature_set,
        worker_index,
        phase_ratio,
        resolve_dynamic_feature_capacity_limit=resolve_dynamic_feature_capacity_limit,
    )


def release_dynamic_feature_capacity(capacity_control: dict) -> None:
    """Release one matrix-heavy worker slot and wake waiters for RAM recheck."""

    with capacity_control["condition"]:
        capacity_control["active_workers"].value = max(0, int(capacity_control["active_workers"].value) - 1)
        capacity_control["condition"].notify_all()


def execute_feature_set_processes(
    pending_by_feature: dict,
    process_payload: dict,
    tasks: List[dict],
    cached_results: dict,
    process_context: Any = None,
    process_target: Any = None,
) -> dict:  # Start, monitor, join, and close one persistent process per active feature set
    """Delegate to :func:`worker_lifecycle.execute_feature_set_processes` with the active runtime."""
    return worker_lifecycle.execute_feature_set_processes(
        pending_by_feature,
        process_payload,
        tasks,
        cached_results,
        process_context,
        process_target,
        _runtime=sys.modules[__name__],
    )


def collect_feature_process_results(
    tasks: List[dict], process_payload: dict
) -> Tuple[List[dict], List[dict]]:  # Reload every final result in original global order and build comparisons
    """
    Delegate to :func:`experiment_transaction.collect_feature_process_results` using the active domain dependencies.
    """
    return experiment_transaction.collect_feature_process_results(
        tasks,
        process_payload,
        _runtime=sys.modules[__name__],
    )


def run_persistent_feature_set_grid(
    original_df: pd.DataFrame,
    file: str,
    source_files: List[str],
    attack_types_combined: Any,
    feature_names: List[Any],
    ga_selected_features: Any,
    pca_n_components: Any,
    rfe_selected_features: Any,
    hp_runs: List[Tuple[bool, dict, dict]],
    augmentation_file_paths: List[str],
    augmentation_ratios: List[float],
    evaluation_plan: List[Tuple[str, bool, Optional[float], str]],
    execution_mode_str: str,
    data_source_label: str,
    config: dict,
    extra_trees_selected_features: Any = None,
    plan_global_ids: Optional[dict] = None,
    canonical_total: Optional[int] = None,
    skip_summary: Optional[dict] = None,
) -> Tuple[List[dict], List[dict]]:  # Coordinate one cache-first persistent feature-set grid
    """Delegate to :func:`worker_lifecycle.run_persistent_feature_set_grid` with the active runtime."""
    _owned_original_df = [original_df]
    del original_df
    return worker_lifecycle.run_persistent_feature_set_grid(
        _owned_original_df,
        file,
        source_files,
        attack_types_combined,
        feature_names,
        ga_selected_features,
        pca_n_components,
        rfe_selected_features,
        hp_runs,
        augmentation_file_paths,
        augmentation_ratios,
        evaluation_plan,
        execution_mode_str,
        data_source_label,
        config,
        extra_trees_selected_features,
        plan_global_ids,
        canonical_total,
        skip_summary,
        _runtime=sys.modules[__name__],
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
        "progress_bar": tqdm(
            total=total_steps, desc=description, file=sys.stdout, disable=not interactive_terminal_attached(sys.stdout)
        ),  # Render shared grid progress interactively only on an attached terminal.
    }  # Return shared denominator, counter, and progress bar


def save_results_with_optional_suffix(
    file, results_list, suffix, base_filename_key, fallback_filename, use_stacking_subdir=False, config=None
):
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

        use_suffix = config.get("stacking", {}).get(
            "use_suffix_filenames", False
        )  # Verify if suffix filenames are configured
        if use_suffix:  # If suffix-based files desired
            base = config.get("stacking", {}).get(base_filename_key, fallback_filename)  # Get base filename from config
            out_name = base.replace('.csv', f"{suffix}.csv")  # Compose suffixed filename
            dataset_root = resolve_dataset_root_path(
                str(file)
            )  # Resolve suffixed export root from file or directory input.
            if use_stacking_subdir:  # If Stacking subdirectory should be used
                out_path = (
                    dataset_root / "Feature_Analysis" / "Stacking" / out_name
                )  # Build path with Stacking subdir from dataset root.
            else:  # Without Stacking subdirectory
                out_path = (
                    dataset_root / "Feature_Analysis" / out_name
                )  # Build path without Stacking subdir from dataset root.
            save_stacking_results(str(out_path), results_list, config=config)  # Save suffixed CSV
        else:  # Default single CSV with extra columns
            save_stacking_results(file, results_list, config=config)  # Save to default location
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def orchestrate_binary_combination(
    file,
    ga_sel,
    pca_n,
    rfe_sel,
    extra_trees_sel,
    base_models,
    hp_params_map,
    hyperparameters_enabled,
    feature_selection_enabled,
    data_augmentation_enabled,
    suffix,
    config=None,
):  # Orchestrate one legacy separate-file grid slice
    """Delegate to :func:`combined_orchestration.orchestrate_binary_combination` with the active runtime."""
    return combined_orchestration.orchestrate_binary_combination(
        file,
        ga_sel,
        pca_n,
        rfe_sel,
        extra_trees_sel,
        base_models,
        hp_params_map,
        hyperparameters_enabled,
        feature_selection_enabled,
        data_augmentation_enabled,
        suffix,
        config,
        _runtime=sys.modules[__name__],
    )


def execute_original_combined_files_evaluation(
    files_to_process,
    ga_sel,
    pca_n,
    rfe_sel,
    extra_trees_sel,
    base_models,
    hp_params_map,
    hyperparameters_enabled,
    feature_selection_enabled,
    suffix,
    config,
):  # Execute one legacy original combined-files grid slice
    """Delegate to :func:`combined_orchestration.execute_original_combined_files_evaluation` with the active runtime."""
    return combined_orchestration.execute_original_combined_files_evaluation(
        files_to_process,
        ga_sel,
        pca_n,
        rfe_sel,
        extra_trees_sel,
        base_models,
        hp_params_map,
        hyperparameters_enabled,
        feature_selection_enabled,
        suffix,
        config,
        _runtime=sys.modules[__name__],
    )


def execute_combined_files_augmentation(
    files_to_process,
    combined_df,
    attack_types,
    feature_names,
    ga_sel,
    pca_n,
    rfe_sel,
    extra_trees_sel,
    base_models,
    hp_params_map,
    hyperparameters_enabled,
    feature_selection_enabled,
    suffix,
    config,
):  # Execute legacy combined-files augmented ratios
    """Delegate to :func:`combined_orchestration.execute_combined_files_augmentation` with the active runtime."""
    return combined_orchestration.execute_combined_files_augmentation(
        files_to_process,
        combined_df,
        attack_types,
        feature_names,
        ga_sel,
        pca_n,
        rfe_sel,
        extra_trees_sel,
        base_models,
        hp_params_map,
        hyperparameters_enabled,
        feature_selection_enabled,
        suffix,
        config,
        _runtime=sys.modules[__name__],
    )


def orchestrate_combined_files_combination(
    files_to_process,
    ga_sel,
    pca_n,
    rfe_sel,
    extra_trees_sel,
    base_models,
    hp_params_map,
    hyperparameters_enabled,
    feature_selection_enabled,
    data_augmentation_enabled,
    suffix,
    config=None,
):  # Orchestrate one legacy combined-files grid slice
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

        status, data = execute_original_combined_files_evaluation(
            files_to_process,
            ga_sel,
            pca_n,
            rfe_sel,
            extra_trees_sel,
            base_models,
            hp_params_map,
            hyperparameters_enabled,
            feature_selection_enabled,
            suffix,
            config,
        )  # Combine files, evaluate original dataset, and persist results
        if status != "ok":  # If evaluation did not succeed
            return status  # Propagate flow control signal to caller

        if data is None:  # Verify that data payload is present before unpacking
            print(
                f"{BackgroundColors.RED}Combined files evaluation returned no data for combo {suffix}.{Style.RESET_ALL}"
            )
            # Signal to break out of combination loop since we cannot proceed without the combined dataset and metadata
            return "break"

        combined_df, attack_types, feature_names = data  # Unpack evaluation results payload

        if data_augmentation_enabled:  # If augmentation requested
            augmentation_signal = execute_combined_files_augmentation(
                files_to_process,
                combined_df,
                attack_types,
                feature_names,
                ga_sel,
                pca_n,
                rfe_sel,
                extra_trees_sel,
                base_models,
                hp_params_map,
                hyperparameters_enabled,
                feature_selection_enabled,
                suffix,
                config,
            )  # Run augmented experiments for all configured ratios
            if augmentation_signal is not None:  # If augmentation returned a flow control signal
                return augmentation_signal  # Propagate signal to caller

        del combined_df, data  # Release combined files evaluation data to free memory
        gc.collect()  # Force garbage collection to reclaim memory from combined files evaluation combination

        try:  # Attempt to remove the cache file now that all results are safely persisted to CSV
            combined_dataset_identity = resolve_combined_files_dataset_identity(
                files_to_process
            )  # Resolve canonical combined directory identity.
            remove_cache_file(
                combined_dataset_identity.rstrip("/"), config
            )  # Remove the directory-based cache once the full combined files evaluation is confirmed complete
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
        input_path,
        dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def execute_both_mode_pipeline(files_to_process, local_dataset_name, config=None):
    """Delegate to :func:`combined_orchestration.execute_both_mode_pipeline` with the active runtime."""
    return combined_orchestration.execute_both_mode_pipeline(
        files_to_process,
        local_dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def execute_combined_files_mode_pipeline(files_to_process, local_dataset_name, config=None):
    """Delegate to :func:`combined_orchestration.execute_combined_files_mode_pipeline` with the active runtime."""
    return combined_orchestration.execute_combined_files_mode_pipeline(
        files_to_process,
        local_dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def execute_binary_mode_pipeline(files_to_process, local_dataset_name, config=None):
    """Execute separate files evaluation classification pipeline only."""
    return path_orchestration.execute_binary_mode_pipeline(
        files_to_process,
        local_dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def process_files_in_path(input_path, dataset_name, config=None):
    """Processes all files in a given input path including file discovery and dataset combination."""
    return path_orchestration.process_files_in_path(
        input_path,
        dataset_name,
        config,
        _runtime=sys.modules[__name__],
    )


def process_dataset_paths(dataset_name, paths, config=None):
    """Processes all paths for a given dataset."""
    return path_orchestration.process_dataset_paths(
        dataset_name,
        paths,
        config,
        _runtime=sys.modules[__name__],
    )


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
        return runtime_timing.calculate_execution_time(start_time, finish_time, convert=to_seconds)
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

        sound_file = config.get("sound", {}).get(
            "file", "./.assets/Sounds/NotificationSound.wav"
        )  # Get sound file from config
        sound_commands = config.get("sound", {}).get("commands", {})  # Get sound commands from config

        if verify_filepath_exists(sound_file):  # If the sound file exists
            if current_os in sound_commands:  # If the platform.system() is in the sound_commands dictionary
                os.system(f"{sound_commands[current_os]} {sound_file}")  # Play the sound
            else:  # If the platform.system() is not in the sound_commands dictionary
                print(
                    f"{BackgroundColors.RED}The {BackgroundColors.CYAN}{current_os}{BackgroundColors.RED} is not in the"
                    f" {BackgroundColors.CYAN}sound_commands dictionary{BackgroundColors.RED}. Please add"
                    f" it!{Style.RESET_ALL}"
                )
        else:  # If the sound file does not exist
            print(
                f"{BackgroundColors.RED}Sound file {BackgroundColors.CYAN}{sound_file}{BackgroundColors.RED} not found."
                f" Make sure the file exists.{Style.RESET_ALL}"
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

    return dataset_discovery.validate_and_resolve_dataset_path(
        dataset_path,
        config,
        BackgroundColors=BackgroundColors,
        get_dataset_name=get_dataset_name,
        send_exception_via_telegram=send_exception_via_telegram,
        verify_filepath_exists=verify_filepath_exists,
    )


def log_resolved_configuration(config: dict) -> None:
    """Delegate to :func:`reporting_pipeline.log_resolved_configuration` with the active runtime."""
    return reporting_pipeline.log_resolved_configuration(
        config,
        _runtime=sys.modules[__name__],
    )


def build_telegram_pipeline_summary(
    config: Optional[dict],
    dataset_path: Optional[str] = None,
    dataset_name: Optional[str] = None,
    classification_mode: Optional[str] = None,
    attack_types_list: Optional[List[Any]] = None,
    include_attack_types: bool = False,
) -> List[str]:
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
    """Delegate to :func:`model_retention.acquire_model_retention_session_lock` using the active domain dependencies."""
    return model_retention.acquire_model_retention_session_lock(
        exclusive,
        _runtime=sys.modules[__name__],
    )


def validate_retirement_matrix_evidence(row: dict, cache_directory: Path, class_names: List[str]) -> None:
    """Delegate to :func:`model_retention.validate_retirement_matrix_evidence` using the active domain dependencies."""
    return model_retention.validate_retirement_matrix_evidence(
        row,
        cache_directory,
        class_names,
        _runtime=sys.modules[__name__],
    )


def validate_retirement_context(row: dict, reference: str, metadata: dict, config: dict) -> Tuple[dict, dict]:
    """Delegate to :func:`model_retention.validate_retirement_context` using the active domain dependencies."""
    return model_retention.validate_retirement_context(
        row,
        reference,
        metadata,
        config,
        _runtime=sys.modules[__name__],
    )


def prune_completed_classifier_models(reference: str, config: dict, *, apply: bool = False) -> dict:
    """Delegate to :func:`model_retention.prune_completed_classifier_models` using the active domain dependencies."""
    return model_retention.prune_completed_classifier_models(
        reference,
        config,
        apply=apply,
        _runtime=sys.modules[__name__],
    )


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
        telegram_module.EXECUTION_ID = (
            execution_id  # Make early Telegram exception formatting use the same ID after setup.
        )

        print(
            f"{BackgroundColors.CLEAR_TERMINAL}{BackgroundColors.BOLD}{BackgroundColors.GREEN}Welcome to the"
            f" {BackgroundColors.CYAN}Classifiers Stacking{BackgroundColors.GREEN} program!{Style.RESET_ALL}\n"
        )  # Output the welcome message

        log_resolved_configuration(config=config)  # Log resolved dataset path and method toggle states
        start_memory_watcher(config=config)  # Start the single watcher sidecar before expensive source-file loading

        test_data_augmentation = config.get("execution", {}).get(
            "test_data_augmentation", True
        )  # Get test augmentation flag from config
        augmentation_ratios = config.get("stacking", {}).get(
            "augmentation_ratios", [0.25, 0.50, 0.75, 1.00]
        )  # Get augmentation ratios from config

        if test_data_augmentation:  # If data augmentation testing is enabled
            print(
                f"{BackgroundColors.BOLD}{BackgroundColors.YELLOW}Training Data Augmentation:"
                f" {BackgroundColors.CYAN}ENABLED{Style.RESET_ALL}"
            )  # Print augmentation enabled message
            print(
                f"{BackgroundColors.GREEN}Will compare original-only training against synthetic-augmented training on"
                " the same original held-out test at ratios:"
                f" {BackgroundColors.CYAN}{[f'{int(r*100)}%' for r in augmentation_ratios]}{Style.RESET_ALL}\n"
            )  # Print augmentation ratios to be evaluated

        start_time = datetime.datetime.now()  # Get the start time of the program

        setup_telegram_bot(
            config=config, start_inbound_listener=True
        )  # Setup Telegram bot and top-level inbound listener if configured
        start_message = (  # Build the isolated startup timestamp notification
            f"Starting Classifiers Stacking at {start_time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        send_telegram_message(TELEGRAM_BOT, start_message)  # Send the startup timestamp as exactly one Telegram message

        _exec_mode = config.get("execution", {}).get("execution_mode", "both")  # Retrieve execution mode from config
        dataset_path_override = config.get("execution", {}).get(
            "dataset_path", None
        )  # Retrieve CLI --dataset-path override

        if dataset_path_override is not None:  # Verify if CLI dataset path was provided
            datasets = validate_and_resolve_dataset_path(
                dataset_path_override, config=config
            )  # Validate and resolve CLI dataset path into datasets dict
        else:  # No CLI override, use config.yaml datasets
            datasets = config.get("dataset", {}).get("datasets", {})  # Get datasets from config

        dataset_names = ", ".join(
            str(name) for name in datasets.keys()
        )  # Consolidate every resolved dataset name for one startup configuration message
        dataset_paths = [
            path for paths in datasets.values() for path in (paths if isinstance(paths, list) else [paths])
        ]  # Flatten resolved dataset paths without changing processing inputs
        dataset_paths_display = ", ".join(
            os.path.relpath(str(path)) for path in dataset_paths
        )  # Format resolved paths consistently with existing startup output
        configuration_lines = build_telegram_pipeline_summary(
            config, dataset_path=dataset_paths_display, dataset_name=dataset_names, classification_mode=_exec_mode
        )  # Build the complete resolved pipeline configuration once
        configuration_message = "\n".join(
            configuration_lines
        )  # Consolidate configuration lines under one device and script prefix
        send_telegram_message(
            TELEGRAM_BOT, configuration_message
        )  # Send all startup configuration as exactly one Telegram message
        set_threads_limit_based_on_ram(
            config=config
        )  # Apply resource limits only after both consolidated startup notifications

        for dataset_name, paths in datasets.items():  # For each dataset in the datasets dictionary
            dataset_name = str(dataset_name).strip()  # Normalize dataset name by removing leading and trailing spaces
            paths = (
                [p.strip() if isinstance(p, str) else p for p in paths] if isinstance(paths, list) else paths
            )  # Normalize paths list by stripping each string entry
            process_dataset_paths(dataset_name, paths, config=config)  # Process all paths for this dataset

        finalize_pending_explainability_jobs(
            config=config, terminate=False
        )  # Wait for asynchronous explainability artifacts before final program reporting
        normal_completion = True  # Mark successful explainability finalization before final success reporting.
        record_recovery_completion()

        finish_time = datetime.datetime.now()  # Get the finish time of the program
        print(
            f"\n{BackgroundColors.GREEN}Start time:"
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
            [
                f"Finished Classifiers Stacking at {finish_time.strftime('%Y-%m-%d %H:%M:%S')} | Execution time:"
                f" {calculate_execution_time(start_time, finish_time)}"
            ],
        )  # Send Telegram message indicating finish
        finalize_memory_watcher(
            config=config, phase="normal_completion", event_outcome="completed"
        )  # Publish normal watcher terminal phase

        play_sound_enabled = config.get("sound", {}).get("enabled", True)  # Get play sound flag from config
        if play_sound_enabled:  # If play sound is enabled
            atexit.register(
                play_sound, config=config
            )  # Register the play_sound function to be called when the program finishes
    except MemoryError as e:  # Handle top-level memory errors with watcher terminal metadata
        write_memory_phase_event(
            "memory_error", config=config, event_outcome=str(e)
        )  # Publish top-level memory error phase
        finalize_memory_watcher(
            config=config, phase="abnormal_completion", event_outcome=f"memory_error:{e}"
        )  # Publish abnormal watcher terminal phase
        print(str(e))  # Print memory error to terminal logs
        report_stacking_execution_failure(
            "Main memory failure",
            e,
            {"execution_mode": config.get("execution", {}).get("execution_mode") if config else None},
        )  # Notify before re-raising top-level memory failure
        raise  # Preserve original MemoryError behavior
    except Exception as e:
        finalize_memory_watcher(
            config=config, phase="abnormal_completion", event_outcome=str(e)
        )  # Publish abnormal watcher terminal phase
        print(str(e))
        report_stacking_execution_failure(
            "Main pipeline failure",
            e,
            {"execution_mode": config.get("execution", {}).get("execution_mode") if config else None},
        )  # Notify before re-raising top-level pipeline failure
        raise
    finally:  # Always finalize queued explainability work before leaving main
        try:
            finalize_memory_watcher(
                config=config, phase="abnormal_completion", event_outcome="leaving_main_without_normal_completion"
            )  # Publish abnormal terminal phase if no earlier terminal event exists
            finalize_pending_explainability_jobs(
                config=config, terminate=not normal_completion
            )  # Finalize or terminate asynchronous explainability work before main exits
        finally:
            try:  # Stop only the top-level inbound listener owned by this process
                if TELEGRAM_BOT is not None:  # Listener exists only when Telegram setup succeeded
                    TELEGRAM_BOT.stop_inbound_listener()  # Stop long-polling before final cleanup leaves main
            except Exception:  # Keep shutdown cleanup from changing pipeline outcome
                pass  # Preserve original main result
            try:
                cleanup_tracked_feature_source_directories(
                    config=config
                )  # Retry exact current-run spill cleanup after every normal, failed, or interrupted execution
            finally:
                retention_lock.close()


if __name__ == "__main__":
    """
    This is the standard boilerplate that calls the main() function.

    :return: None
    """

    try:  # Protect top-level execution to ensure errors are reported and notified
        cli_args = parse_cli_args()  # Parse command-line arguments into namespace
        set_runtime_process_name(
            cli_args.process_name, script_path=__file__
        )  # Apply immediate CLI or generated htop identity before configuration and logging initialization.
        config = initialize_config(
            config_path=cli_args.config, cli_args=cli_args
        )  # Merge configuration from file and CLI
        set_runtime_process_name(
            cli_args.process_name, script_path=__file__, config=config
        )  # Re-apply with merged config so config.yaml can override only when CLI omitted the process name.
        CURRENT_RUNTIME_PROCESS_NAME = resolve_runtime_process_name(
            cli_args.process_name, script_path=__file__, config=config
        )  # Preserve one exact resolved runtime title for spawned children.
        if getattr(cli_args, "cache_statistics_only", False):
            if not Path(cli_args.dataset_path).exists():
                raise ValueError(f"Dataset path does not exist: {cli_args.dataset_path}")
            cache_storage.refresh_dataset_statistics(cli_args.dataset_path, config, _runtime=sys.modules[__name__])
            raise SystemExit(0)  # Reporting never starts training, the watcher or the main logger.
        if getattr(cli_args, "prune_completed_models", None):
            with acquire_model_retention_session_lock(exclusive=True):
                prune_completed_classifier_models(
                    cli_args.dataset_path, config, apply=cli_args.prune_completed_models == "apply"
                )
            raise SystemExit(0)  # Maintenance never starts training or truncates its log.
        initialize_logger(config=config)  # Initialize logger and redirect stdout/stderr to logger
        try:  # Run main and handle user interrupts separately
            main(config=config)  # Invoke main business logic for stacking pipeline
        except KeyboardInterrupt:  # Handle user-initiated interrupts with friendly notification
            try:  # Attempt graceful interrupt notification and cleanup
                print("Execution interrupted by user (KeyboardInterrupt)")  # Inform terminal about user interrupt
                send_telegram_message(
                    TELEGRAM_BOT, ["Stacking pipeline interrupted by user (KeyboardInterrupt)"]
                )  # Notify via Telegram about interrupt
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
        if isinstance(e, SystemExit) and getattr(e, "code", None) in (
            None,
            0,
        ):  # Preserve expected successful CLI exits without error notification
            raise  # Re-raise normal SystemExit success
        try:  # Try to log and notify about the fatal error
            print(f"Fatal error: {e}")  # Print the exception message to terminal for visibility
            report_stacking_execution_failure(
                "Module entry-point failure",
                e,
                {
                    "execution_mode": (
                        config.get("execution", {}).get("execution_mode") if "config" in locals() and config else None
                    )
                },
            )  # Notify before re-raising module-level failure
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
