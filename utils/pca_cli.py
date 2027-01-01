"""Declare PCA options without importing training, notification or supervisor modules."""

import argparse

from utils.oom_policy import add_oom_recovery_arguments


def cache_enabled(value: str) -> bool:
    """Enable caching for 1, true, yes or y regardless of case, treating all other untrimmed tokens as false."""
    return str(value).lower() in ("1", "true", "yes", "y")


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build a fresh PCA parser for the supplied invocation or argparse's default without starting the worker."""
    parser = argparse.ArgumentParser(prog=prog, description="PCA Feature Extraction & Evaluation Tool")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml (overrides auto-detection)")
    parser.add_argument(
        "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
    )
    parser.add_argument("--dataset_path", type=str, default=None, help="Path to the CSV dataset file")
    parser.add_argument(
        "--n_components",
        type=int,
        default=None,
        help="Single number of PCA components to test (overrides n_components_list)",
    )
    parser.add_argument(
        "--n_components_list", type=str, default=None, help="Comma-separated list of PCA component counts to test"
    )
    parser.add_argument(
        "--random_state", type=int, default=None, help="Random seed for reproducibility (overrides config)"
    )
    parser.add_argument(
        "--scale_data",
        dest="scale_data",
        action="store_true",
        default=None,
        help="Enable scaling (overrides config)",
    )
    parser.add_argument(
        "--no-scale_data", dest="scale_data", action="store_false", help="Disable scaling (overrides config)"
    )
    parser.add_argument(
        "--remove_zero_variance",
        dest="remove_zero_variance",
        action="store_true",
        default=None,
        help="Remove zero-variance features (overrides config)",
    )
    parser.add_argument(
        "--no-remove_zero_variance",
        dest="remove_zero_variance",
        action="store_false",
        help="Do not remove zero-variance features (overrides config)",
    )
    parser.add_argument("--max_workers", type=int, default=None, help="Number of parallel workers (overrides config)")
    parser.add_argument(
        "--n_folds", type=int, default=None, help="Number of CV folds (overrides config.cross_validation.n_folds)"
    )
    parser.add_argument(
        "--n_jobs", type=int, default=None, help="Number of parallel jobs for estimators/CV (-1 uses all cores)"
    )
    parser.add_argument(
        "--cpu_processes",
        type=int,
        default=None,
        help="Number of CPU processes for multiprocessing (overrides config.multiprocessing.cpu_processes)",
    )
    parser.add_argument(
        "--caching_enabled",
        type=cache_enabled,
        default=None,
        help="Enable/disable caching (true/false). Overrides config.caching.enabled",
    )
    parser.add_argument("--pickle_protocol", type=int, default=None, help="Pickle protocol (0-5) to use when caching")
    parser.add_argument("--verbose", action="store_true", default=None, help="Enable verbose output (overrides config)")
    parser.add_argument(
        "--skip_train_if_model_exists",
        action="store_true",
        default=None,
        help="Skip training if exported model exists (overrides config)",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Override results directory for PCA exports (overrides config.pca.export.results_dir)",
    )
    parser.add_argument(
        "--results_filename",
        type=str,
        default=None,
        help="Override results filename for PCA exports (overrides config.pca.export.results_filename)",
    )
    parser.add_argument("--target-column", help="Exact target name overriding dataset.target_column")
    add_oom_recovery_arguments(parser)
    return parser
