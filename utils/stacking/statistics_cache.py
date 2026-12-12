"""Read logical experiment runs without mutating their cache artifacts."""

from pathlib import Path
from utils.stacking.statistics_identity import observation_variant
from typing import Any, Callable, Dict, List, Optional, Tuple

RUN_METRICS_FILENAME = "Run_Metrics.csv"  # Store the derived cross-run summary filename.


def strip_known_cache_suffix(filename: str) -> str:
    """
    Strip known cache artifact suffixes from one filename.

    :param filename: Cache artifact filename.
    :return: Primary CSV filename.
    """
    primary_name = str(filename)  # Normalize filename text.
    for suffix in (".bak", ".lock"):  # Traverse supported sibling artifact suffixes.
        if primary_name.endswith(suffix):  # Detect one sibling artifact suffix.
            primary_name = primary_name[: -len(suffix)]  # Remove only the recognized suffix.
    return primary_name  # Return primary-style filename.


def parse_logical_run_filename(filename: str) -> Optional[Tuple[str, int, str]]:
    """
    Parse one logical cache family and run number from a primary CSV filename.

    :param filename: Primary CSV filename.
    :return: Tuple of family filename, run number, and primary filename, or None.
    """
    primary_name = strip_known_cache_suffix(filename)  # Normalize backup and lock names to primary names.
    if primary_name == RUN_METRICS_FILENAME:  # Exclude the derived summary artifact.
        return None  # Return no logical cache run.
    if not primary_name.endswith(".csv"):  # Exclude non-CSV artifacts.
        return None  # Return no logical cache run.
    stem = primary_name[:-4]  # Remove the CSV suffix for run parsing.
    marker = "_Run_"  # Define the existing run-number delimiter.
    if marker not in stem:
        return None
    family_stem, run_text = stem.rsplit(marker, 1)  # Split only the final run marker.
    if not run_text.isascii() or not run_text.isdecimal() or run_text.startswith("0"):  # Reject malformed run suffixes.
        return None  # Return no logical cache run.
    return f"{family_stem}.csv", int(run_text), primary_name  # Return run-specific cache identity.


def discover_logical_cache_runs(cache_directory: Path) -> List[dict]:
    """
    Discover logical cache runs from primary, backup, and lock artifacts.

    :param cache_directory: Cache_Results directory to scan.
    :return: Deterministically ordered logical cache run records.
    """
    logical_runs: Dict[Tuple[str, int], dict] = {}  # Accumulate one record per family and run.
    if not cache_directory.is_dir():  # Handle absent cache directory as empty source state.
        return []  # Return no logical runs.
    candidates = sorted(cache_directory.iterdir(), key=lambda path: path.name)  # Traverse entries deterministically.
    for candidate in candidates:  # Process each candidate artifact.
        if not candidate.is_file():  # Ignore directories and special files.
            continue  # Move to next cache entry.
        parsed = parse_logical_run_filename(candidate.name)  # Parse existing cache naming semantics.
        if parsed is None:  # Ignore unrelated artifacts.
            continue  # Move to next cache entry.
        family_name, run_number, primary_name = parsed  # Unpack logical cache identity.
        record_key = (family_name, run_number)  # Build stable logical run key.
        logical_runs[record_key] = {  # Store one logical run record.
            "family": family_name,  # Store cache family name.
            "run": run_number,  # Store logical run number.
            "primary": cache_directory / primary_name,  # Store primary cache path.
        }
    ordered_keys = sorted(logical_runs, key=lambda item: (item[0], item[1]))  # Sort by family and run.
    return [logical_runs[key] for key in ordered_keys]  # Return family-then-run order.


def read_logical_cache_dataframe(
    record: dict,  # Receive logical cache run metadata.
    config: dict,  # Receive runtime configuration.
    read_validated_cache_file: Callable[..., Tuple[Any, dict]],  # Receive production cache reader.
    merge_valid_cache_snapshots: Callable[..., Tuple[Any, dict]],  # Receive production cache merger.
    cache_file_lock: Callable[..., Any],  # Receive production cache lock.
    *,
    on_source: Optional[Callable[[dict], None]] = None,
) -> Optional[Any]:
    """
    Read one logical cache run without modifying Run_N artifacts.

    :param record: Logical cache run record.
    :param config: Runtime configuration dictionary.
    :param read_validated_cache_file: Production cache CSV reader.
    :param merge_valid_cache_snapshots: Production in-memory cache merge function.
    :param cache_file_lock: Production cache lock context manager.
    :return: Prepared cache DataFrame, or None.
    """
    from utils.stacking.cache_storage import read_cache_pair

    run_number = int(record["run"])
    primary = str(record["primary"])
    with cache_file_lock(primary, exclusive=False):
        snapshots, failures = read_cache_pair(primary, config, run_number, read_validated_cache_file)
    if on_source is not None:
        for kind, path in (("canonical", Path(primary)), ("canonical_backup", Path(f"{primary}.bak"))):
            status = {
                "cache_family": record["family"],
                "experiment_run": run_number,
                "source": path.name,
                "status": "missing",
                "rows": 0,
                "error": "",
            }
            if kind in snapshots:
                status.update(status="valid", rows=len(snapshots[kind][1]))
            elif kind in failures:
                status.update(status="invalid", error=str(failures[kind][1]))
            on_source(status)
    if not snapshots:
        return None
    if len(snapshots) == 1:
        return next(iter(snapshots.values()))[1]
    primary_entry = snapshots.get("canonical")
    backup_entry = snapshots.get("canonical_backup")
    merged, _ = merge_valid_cache_snapshots(
        primary_entry[1] if primary_entry else None,
        backup_entry[1] if backup_entry else None,
        config=config,
        expected_experiment_run=run_number,
        source_path=primary,
    )
    return merged


def group_logical_cache_runs(
    cache_directory: Path,  # Receive Cache_Results directory.
    config: dict,  # Receive runtime configuration.
    build_cache_identity_from_row: Callable[[Any], tuple],  # Receive production identity function.
    read_validated_cache_file: Callable[..., Tuple[Any, dict]],  # Receive production cache reader.
    merge_valid_cache_snapshots: Callable[..., Tuple[Any, dict]],  # Receive production cache merger.
    cache_file_lock: Callable[..., Any],  # Receive production cache lock.
    *,
    on_source: Optional[Callable[[dict], None]] = None,
) -> Dict[tuple, dict]:
    """
    Group authoritative logical cache rows by production experiment identity.

    :param cache_directory: Cache_Results directory to scan.
    :param config: Runtime configuration dictionary.
    :param build_cache_identity_from_row: Production cache identity function.
    :param read_validated_cache_file: Production cache CSV reader.
    :param merge_valid_cache_snapshots: Production in-memory cache merge function.
    :param cache_file_lock: Production cache lock context manager.
    :return: Grouped observations by exact experiment identity.
    """
    grouped: Dict[tuple, dict] = {}  # Accumulate grouped observations.
    blocked = set()
    for record in discover_logical_cache_runs(cache_directory):  # Traverse one logical cache artifact per family.
        cache_df = read_logical_cache_dataframe(  # Load authoritative in-memory rows for this run.
            record,  # Pass logical run record.
            config,  # Pass runtime configuration.
            read_validated_cache_file,  # Pass production cache reader.
            merge_valid_cache_snapshots,  # Pass production cache merger.
            cache_file_lock,  # Pass production cache lock.
            on_source=on_source,
        )
        if cache_df is None:  # Ignore unrecoverable logical runs.
            continue  # Move to next logical run.
        for _, row in cache_df.iterrows():  # Traverse production-prepared rows in stored order.
            result_row = row.to_dict()  # Convert pandas row to normal mapping for identity and output.
            identity: tuple = (
                record["family"],
                build_cache_identity_from_row(result_row),
            )  # Reuse production identity.
            previous = grouped.get(identity)
            if previous is not None and observation_variant(previous["representative"]) != observation_variant(
                result_row
            ):
                identity = (*identity, observation_variant(result_row))
            group = grouped.setdefault(  # Create grouped observation record.
                identity,  # Use cache-family plus production identity.
                {"representative": result_row, "runs": set(), "run_rows": {}},  # Store group state.
            )
            run_number = int(record["run"])  # Resolve the current logical run number.
            if run_number < min(group["runs"], default=run_number):  # Prefer lowest-run representative.
                group["representative"] = result_row  # Store earlier representative row.
            from utils.stacking.cache_identity import measurement_token

            if (identity, run_number) in blocked:
                continue
            prior = group['run_rows'].get(run_number)
            if prior is not None and measurement_token(prior) != measurement_token(result_row):
                blocked.add((identity, run_number))
                group['runs'].discard(run_number)
                group['run_rows'].pop(run_number)
                if on_source is not None:
                    on_source(
                        {
                            'cache_family': record['family'],
                            'source': record['primary'].name,
                            'status': 'conflicting_results',
                            'experiment_run': run_number,
                            'rows': 0,
                            'error': 'Conflicting scientific measurements',
                        }
                    )
                continue
            group["runs"].add(run_number)  # Count each logical run once per identity.
            group["run_rows"][run_number] = result_row  # Store one authoritative observation per logical run.
    return {key: group for key, group in grouped.items() if group["runs"]}  # Withhold contradictory observations.


def statistics_root(cache_directory: Path, config: dict) -> Path:
    """Resolve an output root outside the configured cache tree."""
    relative = Path(config.get("stacking", {}).get("cache_results_subdir", "Cache_Results"))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Invalid cache_results_subdir for statistics")
    root = cache_directory.resolve()
    for _ in relative.parts:
        root = root.parent
    if (root / relative).resolve() != cache_directory.resolve():
        raise ValueError("Cache directory does not match configured layout")
    output = root / "Statistics"
    if output.resolve().parent != root or output.resolve() == cache_directory.resolve():
        raise ValueError("Statistics must be outside the cache directory")
    if cache_directory.resolve() in output.resolve().parents or output.resolve() in cache_directory.resolve().parents:
        raise ValueError("Statistics and cache directories must not overlap")
    return output
