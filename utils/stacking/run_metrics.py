"""Historical import paths for Stacking statistics and report publication."""

from pathlib import Path
from typing import Any, Callable, List, Tuple

from utils.stacking.statistics_cache import (
    RUN_METRICS_FILENAME,
    discover_logical_cache_runs,
    group_logical_cache_runs,
    parse_logical_run_filename,
    read_logical_cache_dataframe,
    statistics_root,
    strip_known_cache_suffix,
)
from utils.stacking.statistics_summary import (
    AGGREGATED_METRICS,
    EXPERIMENT_CONFIGURATION_COLUMNS,
    build_run_metrics_header,
    build_summary_rows,
    calculate_metric_statistics,
    finite_number,
    format_summary_value,
    student_t_critical,
)

__all__ = [
    "AGGREGATED_METRICS",
    "EXPERIMENT_CONFIGURATION_COLUMNS",
    "RUN_METRICS_FILENAME",
    "build_run_metrics_header",
    "build_summary_rows",
    "calculate_metric_statistics",
    "discover_logical_cache_runs",
    "finite_number",
    "format_summary_value",
    "group_logical_cache_runs",
    "parse_logical_run_filename",
    "read_logical_cache_dataframe",
    "statistics_root",
    "strip_known_cache_suffix",
    "student_t_critical",
    "write_rows_atomically",
    "write_run_metrics_summary",
]


def write_rows_atomically(output_path: Path, header: List[str], rows: List[dict]) -> None:
    """
    Write summary rows through a same-directory atomic replacement.

    :param output_path: Final Run_Metrics.csv path.
    :param header: Ordered CSV header.
    :param rows: Ordered summary rows.
    :return: None.
    """
    from utils.stacking.statistics_export import write_rows_atomically as publish_rows

    publish_rows(output_path, header, rows)


def write_run_metrics_summary(
    cache_path: str,  # Receive any run-specific cache path in target directory.
    config: dict,  # Receive runtime configuration.
    build_cache_identity_from_row: Callable[[Any], tuple],  # Receive production identity function.
    read_validated_cache_file: Callable[..., Tuple[Any, dict]],  # Receive production cache reader.
    merge_valid_cache_snapshots: Callable[..., Tuple[Any, dict]],  # Receive production cache merger.
    cache_file_lock: Callable[..., Any],  # Receive production cache lock.
) -> dict:
    """
    Rebuild Run_Metrics.csv from authoritative logical cache runs.

    :param cache_path: Any run-specific cache path inside the target Cache_Results directory.
    :param config: Runtime configuration dictionary.
    :param build_cache_identity_from_row: Production cache identity function.
    :param read_validated_cache_file: Production cache CSV reader.
    :param merge_valid_cache_snapshots: Production in-memory cache merge function.
    :param cache_file_lock: Production cache lock context manager.
    :return: Summary metadata including path and row count.
    """
    # Keep the historical public entry point while using the same report publication contract.
    from utils.stacking.statistics_export import refresh_cache_statistics

    result = refresh_cache_statistics(
        cache_path,
        config,
        build_cache_identity_from_row,
        read_validated_cache_file,
        merge_valid_cache_snapshots,
        cache_file_lock,
    )
    return {
        "path": str(Path(result["path"]) / "Across_Runs" / RUN_METRICS_FILENAME),
        "rows": result["configurations"],
        "logical_runs": result["logical_runs"],
    }
