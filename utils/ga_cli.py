"""Declare genetic feature search arguments without importing the training worker."""

import argparse

from utils.oom_policy import add_oom_recovery_arguments


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Construct the feature selection parser without parsing arguments or initializing a worker."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Genetic Algorithm for Feature Selection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--target-column", help="Classification target (overrides dataset.target_column)")
    parser.add_argument("--csv-path", type=str, help="Path to CSV dataset file or directory")
    parser.add_argument("--files-to-ignore", type=str, nargs="*", help="List of files to ignore")
    parser.add_argument("--test-size", type=float, help="Test set size (0.0-1.0)")

    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--runs", type=int, help="Number of GA runs")
    parser.add_argument("--skip-train", action="store_true", help="Skip training if model exists")
    parser.add_argument("--no-resume", action="store_true", help="Disable progress resumption")
    add_oom_recovery_arguments(parser)
    parser.add_argument("--no-sound", action="store_true", help="Disable sound notification")

    parser.add_argument("--n-generations", type=int, help="Number of GA generations")
    parser.add_argument("--min-pop", type=int, help="Minimum population size")
    parser.add_argument("--max-pop", type=int, help="Maximum population size")
    parser.add_argument("--cxpb", type=float, help="Crossover probability")
    parser.add_argument("--mutpb", type=float, help="Mutation probability")

    parser.add_argument("--cv-folds", type=int, help="Number of cross-validation folds")

    parser.add_argument("--early-stop-acc", type=float, help="Early stop accuracy threshold")
    parser.add_argument("--early-stop-folds", type=int, help="Early stop folds")
    parser.add_argument("--early-stop-gens", type=int, help="Early stop generations")

    parser.add_argument("--n-jobs", type=int, help="Number of parallel jobs (-1 for all)")
    parser.add_argument("--cpu-processes", type=int, help="Initial CPU processes")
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
    parser.add_argument("--migrate-ga-hybrid-from", help="Stopped approved hybrid recovery snapshot (after validation)")
    parser.add_argument(
        "--migrate-ga-v2-from", help="Stopped v2 recovery backup containing source snapshots and ga_progress"
    )

    parser.add_argument(
        "--telegram-progress-pct",
        type=int,
        help="Send Telegram progress updates every N percent of generations (default from config)",
    )

    parser.add_argument("--no-monitor", action="store_true", help="Disable resource monitoring")
    parser.add_argument("--monitor-interval", type=int, help="Monitor interval in seconds")

    parser.add_argument("--config", type=str, help="Path to configuration file (YAML or .env)")
    parser.add_argument(
        "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
    )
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
    return parser
