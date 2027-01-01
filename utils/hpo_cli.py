"""Construct the optimization parser without starting a search."""

import argparse

from utils import hpo_controls
from utils.oom_policy import add_oom_recovery_arguments


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build the search CLI without importing the optimizer or resolving runtime settings.

    Leave prog unset to use argparse's invocation name. Preserve the worker's
    registration order, suppressed target and tri-state switches for YAML merging.
    """
    from utils.stacking.target_resolution import TargetColumn

    parser = argparse.ArgumentParser(prog=prog, description="Hyperparameters optimization runner")
    parser.add_argument(
        "--target-column", action=TargetColumn, default=argparse.SUPPRESS, help="Override dataset.target_column for HPO"
    )
    parser.add_argument("--config", type=str, help="Path to config.yaml file")
    parser.add_argument("--process-name", type=str, help="Process title displayed by htop and similar tools")
    parser.add_argument("--verbose", action="store_true", default=None, help="Enable verbose output (overrides config)")
    parser.add_argument(
        "--no-verbose", dest="verbose", action="store_false", help="Disable verbose output (overrides config)"
    )
    parser.add_argument("--n-jobs", "--n_jobs", type=int, help="Number of parallel jobs (overrides config)")
    parser.add_argument(
        "--skip-train-if-model-exists",
        "--skip_train_if_model_exists",
        action="store_true",
        default=None,
        help="Skip training if model exists (overrides config)",
    )
    parser.add_argument(
        "--no-skip-train-if-model-exists",
        "--no-skip_train_if_model_exists",
        dest="skip_train_if_model_exists",
        action="store_false",
        help="Disable skip training if model exists (overrides config)",
    )
    parser.add_argument(
        "--low-memory",
        "--low_memory",
        action="store_true",
        default=None,
        help="Enable low memory mode (overrides config)",
    )
    parser.add_argument(
        "--no-low-memory",
        "--no-low_memory",
        dest="low_memory",
        action="store_false",
        help="Disable low memory mode (overrides config)",
    )
    parser.add_argument("--results-dir", "--results_dir", type=str, help="Results directory (overrides config)")
    parser.add_argument(
        "--results-filename", "--results_filename", type=str, help="Results CSV filename (overrides config)"
    )
    parser.add_argument(
        "--model-export-base-dir",
        "--model_export_base_dir",
        type=str,
        help="Model export base directory (overrides config)",
    )
    parser.add_argument("--cache-prefix", "--cache_prefix", type=str, help="Cache file prefix (overrides config)")
    parser.add_argument(
        "--svm-max-iter", "--svm_max_iter", type=int, help="Maximum SVC solver iterations (overrides config)"
    )
    parser.add_argument(
        "--sample-fraction",
        "--sample_fraction",
        type=float,
        help="Subsample fraction for grid-search training data (overrides config)",
    )
    parser.add_argument(
        "--use-linear-svc-for-linear-kernel",
        action="store_true",
        default=None,
        help="Enable LinearSVC substitution for linear kernel (overrides config)",
    )
    parser.add_argument(
        "--no-use-linear-svc-for-linear-kernel",
        dest="use_linear_svc_for_linear_kernel",
        action="store_false",
        help="Disable LinearSVC substitution for linear kernel (overrides config)",
    )
    parser.add_argument(
        "--enable-parallel-for-non-n-jobs-classifiers",
        "--enable_parallel_for_non_n_jobs_classifiers",
        action="store_true",
        default=None,
        help="Enable parallel execution for non-n_jobs classifiers (overrides config)",
    )
    parser.add_argument(
        "--disable-parallel-for-non-n-jobs-classifiers",
        "--no-enable_parallel_for_non_n_jobs_classifiers",
        dest="enable_parallel_for_non_n_jobs_classifiers",
        action="store_false",
        help="Disable parallel execution for non-n_jobs classifiers (overrides config)",
    )
    parser.add_argument(
        "--dataset-path", "--dataset_path", type=str, help="Path to a dataset directory or single CSV file to process"
    )
    parser.add_argument("--csv", type=str, help="Path to a single CSV file to process")
    parser.add_argument(
        "--feature-sets",
        help="Comma-separated independent strategies: full,ga,rfe,pca,extra_trees,explicit; default full",
    )
    parser.add_argument(
        "--explicit-features",
        help='Ordered JSON array of feature names, e.g. ["Flow Duration","Packet Length"]',
    )
    parser.add_argument("--models", help="Comma-separated enabled classifier names (overrides YAML)")
    hpo_controls.add_arguments(parser)
    add_oom_recovery_arguments(parser)
    return parser
