"""Declare Extra Trees arguments without importing the selector or initializing recovery."""

import argparse

from utils.oom_policy import add_oom_recovery_arguments


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build the selector parser for an optional invocation name without parsing arguments or starting the worker."""
    parser = argparse.ArgumentParser(prog=prog, description="Extra Trees feature selection for DDoS-Detector")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--target-column", help="Exact target name overriding dataset.target_column")
    add_oom_recovery_arguments(parser)
    parser.add_argument(
        "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
    )
    parser.add_argument(
        "--dataset-path", "--dataset_path", dest="dataset_path", type=str, default=None, help="Path to dataset CSV"
    )
    parser.add_argument(
        "--combined-files",
        dest="combined_files",
        action="store_true",
        default=False,
        help="Treat dataset path as a directory of CSV files and combine them in memory",
    )
    parser.add_argument(
        "--n-features-to-select",
        dest="n_features_to_select",
        type=int,
        default=None,
        help="Number of Extra Trees features to select",
    )
    parser.add_argument(
        "--n-estimators", dest="n_estimators", type=int, default=None, help="Number of Extra Trees estimators"
    )
    parser.add_argument("--random-state", dest="random_state", type=int, default=None, help="Random seed")
    parser.add_argument("--n-jobs", dest="n_jobs", type=int, default=None, help="Extra Trees worker threads")
    parser.add_argument(
        "--cv-folds",
        dest="cv_folds",
        type=int,
        default=None,
        help="Training-partition StratifiedKFold count for selector diagnostics",
    )
    parser.add_argument(
        "--disable-cv",
        dest="disable_cv",
        action="store_true",
        default=False,
        help="Disable training-partition CV diagnostics",
    )
    parser.add_argument(
        "--results-dir",
        "--results_dir",
        dest="results_dir",
        type=str,
        default=None,
        help="Results directory relative to dataset directory",
    )
    parser.add_argument(
        "--results-filename", dest="results_filename", type=str, default=None, help="Results CSV filename"
    )
    parser.add_argument(
        "--results-csv-columns",
        dest="results_csv_columns",
        type=str,
        default=None,
        help="Comma-separated Extra Trees result CSV columns",
    )
    parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging")
    return parser
