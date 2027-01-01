"""Declare RFE options without initializing selection, notification or recovery services."""

import argparse

from utils.oom_policy import add_oom_recovery_arguments


def cache_enabled(value: str) -> bool:
    """Enable RFE caching only for untrimmed 1, true, yes or y tokens, ignoring letter case."""
    return str(value).lower() in ("1", "true", "yes", "y")


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Construct fresh RFE declarations without consuming arguments, applying a title or reading configuration."""
    parser = argparse.ArgumentParser(prog=prog, description="Run RFE pipeline")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
    )
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--n_features_to_select", type=int, default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--estimator", type=str, default=None)
    parser.add_argument("--random_state", type=int, default=None)
    parser.add_argument("--n_folds", type=int, default=None)
    parser.add_argument("--n_jobs", type=int, default=None)
    parser.add_argument("--cpu_processes", type=int, default=None)
    parser.add_argument("--caching_enabled", type=cache_enabled, default=None)
    parser.add_argument("--pickle_protocol", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip_train_if_model_exists", action="store_true")
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Override results directory for RFE exports (overrides config.rfe.export.results_dir)",
    )
    parser.add_argument(
        "--results_filename",
        type=str,
        default=None,
        help="Override results filename for RFE exports (overrides config.rfe.export.results_filename)",
    )
    parser.add_argument("--target-column", help="Classification target (overrides dataset.target_column)")
    add_oom_recovery_arguments(parser)
    return parser
