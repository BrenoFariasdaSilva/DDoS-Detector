"""Cache storage implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from collections import OrderedDict
from threading import RLock
import copy

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from utils.stacking.cache_identity import (
    ResumeCache,
    register_result,
    result_variant,
    validated_rows,
    UnsupportedCacheSchemaError,
)
from utils.filesystem_sync import flush_and_sync, sync_directory
from utils.stacking.dashboard_events import publish_cache_event
from utils.stacking.statistics_export import refresh_cache_statistics
from utils.stacking.synthetic_provenance import assert_synthetic_namespace
from utils.stacking.canonical_cache import reconcile, computed_provenance, metadata, base_identity


def get_cache_thread_lock(
    cache_path,
    *,
    _runtime,
):
    """
    Resolve the process-local reentrant lock for one cache destination.

    :param cache_path: Primary cache CSV path.
    :return: Reentrant lock dedicated to the normalized cache path.
    """

    normalized_path = _runtime.os.path.abspath(cache_path)  # Normalize equivalent path spellings to one lock identity.
    with _runtime.CACHE_THREAD_LOCKS_GUARD:  # Serialize lock lookup and creation across local threads.
        cache_lock = _runtime.CACHE_THREAD_LOCKS.get(
            normalized_path
        )  # Read an existing destination lock when available.
        if cache_lock is None:  # Create the destination lock only once per process.
            cache_lock = _runtime.threading.RLock()  # Allow nested production cache operations in the owning thread.
            _runtime.CACHE_THREAD_LOCKS[normalized_path] = (
                cache_lock  # Register the new destination lock for later callers.
            )

    return cache_lock  # Return the stable process-local destination lock.


def cache_file_lock(
    cache_path,
    exclusive=True,
    *,
    _runtime,
):
    """
    Coordinate one cache operation across local threads and independent processes.

    :param cache_path: Primary cache CSV path.
    :param exclusive: Whether the operation requires an exclusive operating-system lock.
    :return: Context manager yielding the opened lock file.
    """

    thread_lock = _runtime.get_cache_thread_lock(
        cache_path
    )  # Resolve the process-local lock before opening the shared lock file.
    thread_lock.acquire()  # Prevent local threads from relying on process-level lock semantics alone.
    lock_file = None  # Track the lock file object for reliable release.
    file_lock_acquired = False  # Track successful operating-system lock acquisition separately from file opening.

    try:  # Acquire the operating-system lock and yield protected access.
        lock_path = _runtime.get_cache_lock_path(cache_path)  # Resolve the sibling synchronization file.
        _runtime.os.makedirs(
            _runtime.os.path.dirname(_runtime.os.path.abspath(lock_path)), exist_ok=True
        )  # Ensure the destination directory exists before locking.
        lock_file = open(lock_path, "a+b")  # Open a stable sibling inode shared by independent program instances.
        lock_mode = (
            _runtime.fcntl.LOCK_EX if exclusive else _runtime.fcntl.LOCK_SH
        )  # Select writer or reader synchronization semantics.
        _runtime.fcntl.flock(
            lock_file.fileno(), lock_mode
        )  # Hold the process-safe lock for the complete protected operation.
        file_lock_acquired = True  # Record successful acquisition before transferring control to the caller.
        yield lock_file  # Transfer protected execution to the caller.
    finally:  # Release both synchronization layers even when the operation fails.
        if lock_file is not None:  # Release the operating-system resource only when opening succeeded.
            try:  # Preserve the caller's original exception during lock release.
                if file_lock_acquired:  # Avoid unlocking a descriptor whose acquisition failed.
                    _runtime.fcntl.flock(
                        lock_file.fileno(), _runtime.fcntl.LOCK_UN
                    )  # Release the process-safe file lock.
            except OSError:  # Preserve the original cache-operation failure when explicit unlock is unavailable.
                pass  # Rely on descriptor closure to release the operating-system lock.
            finally:  # Close the descriptor even when unlocking reports an error.
                lock_file.close()  # Close the sibling lock file descriptor.
        thread_lock.release()  # Release the process-local lock after the file lock is no longer held.


_VALIDATED_SNAPSHOTS: OrderedDict = OrderedDict()
_VALIDATED_SNAPSHOT_LOCK = RLock()


def read_validated_cache_file(cache_path, config=None, expected_experiment_run=None, *, _runtime):
    """Reuse unchanged validated bytes while callers retain the normal file lock."""
    if config is None:
        config = _runtime.CONFIG
    run = _runtime.get_current_experiment_run(config) if expected_experiment_run is None else expected_experiment_run

    def revision():
        stat = _runtime.os.stat(cache_path)
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    observed = revision()
    key = (
        _runtime.os.path.abspath(cache_path),
        observed,
        run,
        tuple(_runtime.get_cache_results_csv_columns(config)),
        config.get("_statistics_only", False),
        config.get("stacking", {}).get("methods", {}).get("feature_selection", True),
        id(_runtime.prepare_cache_dataframe),
        id(_runtime.pd.read_csv),
    )
    with _VALIDATED_SNAPSHOT_LOCK:
        if key in _VALIDATED_SNAPSHOTS:
            _VALIDATED_SNAPSHOTS.move_to_end(key)
            result = copy.deepcopy(_VALIDATED_SNAPSHOTS[key])
        else:
            result = _read_validated_cache_file(cache_path, config, expected_experiment_run, _runtime=_runtime)
            _VALIDATED_SNAPSHOTS[key] = copy.deepcopy(result)
            while len(_VALIDATED_SNAPSHOTS) > 16:
                _VALIDATED_SNAPSHOTS.popitem(last=False)
        if observed != revision():
            _VALIDATED_SNAPSHOTS.pop(key, None)
            raise RuntimeError("Cache changed during validation")
        return result


def _read_validated_cache_file(
    cache_path,
    config=None,
    expected_experiment_run=None,
    *,
    _runtime,
):
    """
    Read, normalize, and deserialize one cache file before it is trusted.

    :param cache_path: Cache CSV path to validate.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :return: Prepared DataFrame and production resume dictionary.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = _runtime.CONFIG  # Assign the global configuration reference.

    low_memory = config.get("execution", {}).get("low_memory", False)  # Read the configured pandas memory mode.
    header = _runtime.pd.read_csv(cache_path, nrows=0).columns
    raw_df = _runtime.pd.read_csv(
        cache_path,
        low_memory=low_memory,
        float_precision="round_trip",
        converters={column: str for column in header if str(column).strip() == 'hpo_parameter_sources'},
    )  # Parse the complete CSV before trusting its contents.
    raw_df.columns = raw_df.columns.str.strip()
    from utils.stacking.cache_migration import SCHEMA_VERSION

    if "cache_schema_version" in raw_df:
        versions = _runtime.pd.to_numeric(raw_df["cache_schema_version"], errors="coerce")
        if (versions > SCHEMA_VERSION).any():
            raise UnsupportedCacheSchemaError(f"Unsupported cache schema version newer than {SCHEMA_VERSION}")
    if raw_df.empty:  # Reject header-only or truncated cache files without recoverable entries.
        raise ValueError("Cache file contains no result rows")  # Surface empty cache content to recovery logic.
    source_columns = {
        str(column).strip() for column in raw_df.columns
    }  # Normalize source column names for compatibility validation.
    from utils.stacking.cache_schema import validate_columns, validate_hpo_sources

    try:
        validate_columns(source_columns, _runtime.get_cache_results_csv_columns(config), cache_path)
        if 'hpo_parameter_sources' in raw_df:
            validate_hpo_sources(raw_df['hpo_parameter_sources'])
    except ValueError as error:
        raise UnsupportedCacheSchemaError(str(error)) from error
    missing_identity_columns = {
        "feature_set",
        "model_name",
    } - source_columns  # Require the established minimum resume identity fields.
    if missing_identity_columns:  # Reject unrelated or structurally invalid CSV files.
        raise ValueError(
            f"Cache file is missing identity columns: {sorted(missing_identity_columns)}"
        )  # Surface exact structural damage.
    run_index = (
        _runtime.get_current_experiment_run(config)
        if expected_experiment_run is None
        else _runtime.validate_experiment_runs(expected_experiment_run, "filename experiment_run")
    )  # Resolve expected row run.
    raw_df = _runtime.normalize_stacking_metric_columns(raw_df)
    if "top_features" in raw_df:
        if "features_list" not in raw_df:
            raw_df["features_list"] = raw_df["top_features"]
        else:
            raw_df["features_list"] = raw_df["features_list"].fillna(raw_df["top_features"])
    source_row_count = len(raw_df)
    raw_df = validated_rows(
        raw_df, run_index, _runtime, cache_path, statistics_only=config.get("_statistics_only", False)
    )
    valid_row_count = len(raw_df)
    prepared_df = _runtime.prepare_cache_dataframe(
        raw_df, config=config, expected_experiment_run=run_index, source_path=cache_path
    )  # Normalize legacy and current schemas through the production path.
    cache_dict = _runtime.deserialize_cache_dataframe(
        prepared_df
    )  # Prove every normalized row can be deserialized by resume logic.
    if not cache_dict:  # Reject content that produced no recoverable resume entries.
        raise ValueError(
            "Cache file produced no recoverable result entries"
        )  # Surface invalid deserialization to recovery logic.

    prepared_df.attrs["cache_source_counts"] = {
        "read": source_row_count,
        "valid": valid_row_count,
        "invalid": source_row_count - valid_row_count,
        "duplicates": valid_row_count - len(prepared_df),
    }
    return prepared_df, cache_dict  # Return the validated canonical rows and their resume representation.


def merge_valid_cache_snapshots(
    primary_df,
    backup_df,
    config=None,
    expected_experiment_run=None,
    source_path='cache snapshots',
    *,
    _runtime,
):
    """
    Merge validated primary and backup cache snapshots without losing distinct rows.

    :param primary_df: Validated primary cache DataFrame, or None.
    :param backup_df: Validated backup cache DataFrame, or None.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source label used in validation errors.
    :return: Prepared merged DataFrame and production resume dictionary.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = _runtime.CONFIG  # Assign the global configuration reference.

    frames = [
        frame for frame in (backup_df, primary_df) if frame is not None
    ]  # Preserve primary rows over backup rows for duplicate identities.
    if not frames:  # Reject callers that have no validated cache content.
        raise ValueError("No valid cache snapshots were supplied")  # Surface invalid recovery state.
    merged_df = _runtime.prepare_cache_dataframe(
        _runtime.pd.concat(frames, ignore_index=True),
        config=config,
        expected_experiment_run=expected_experiment_run,
        source_path=source_path,
    )  # Normalize and deduplicate the union of valid cache rows.
    merged_cache = _runtime.deserialize_cache_dataframe(
        merged_df
    )  # Build the same resume mapping used by cache recovery.
    if not merged_cache:  # Reject a union that cannot recover any experiment identity.
        raise ValueError(
            "Merged cache snapshots produced no recoverable result entries"
        )  # Surface invalid recovery state.
    return merged_df, merged_cache  # Return merged rows and resume entries.


def migrate_legacy_cache_file_for_run(
    csv_path,
    config=None,
    *,
    _runtime,
):
    """
    Copy valid unsuffixed cache or final rows into the run 1 cache file.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established configuration fallback.
    if _runtime.get_current_experiment_run(config) != 1:  # Legacy unsuffixed rows represent run 1 only.
        return  # Leave later run caches untouched.
    cache_path = _runtime.get_cache_file_path(
        csv_path, config=config, experiment_run=1, legacy=False
    )  # Resolve the run 1 cache path.
    legacy_cache_path = _runtime.get_cache_file_path(
        csv_path, config=config, experiment_run=1, legacy=True
    )  # Resolve the old unsuffixed cache path.
    legacy_final_path = _runtime.get_stacking_results_file_path(
        csv_path, config=config, experiment_run=1, legacy=True
    )  # Resolve the old unsuffixed final result path.
    legacy_paths = [
        path
        for path in (legacy_cache_path, str(legacy_final_path))
        if path != cache_path and _runtime.os.path.isfile(path)
    ]  # Collect only existing legacy sources.
    if not legacy_paths:  # Return immediately when no legacy source exists.
        return  # Preserve normal cache loading.

    with _runtime.cache_file_lock(cache_path, exclusive=True):  # Serialize migration with every run 1 cache writer.
        backup_path = _runtime.get_cache_backup_path(cache_path)  # Resolve the run 1 backup path.
        primary_df = None  # Track a valid run 1 primary cache.
        backup_df = None  # Track a valid run 1 backup cache.
        if _runtime.os.path.isfile(cache_path):  # Prefer the existing run 1 primary when valid.
            try:  # Read the current primary through production validation.
                primary_df, _ = _runtime.read_validated_cache_file(
                    cache_path, config=config
                )  # Accept only validated run 1 rows.
            except Exception as exc:  # Keep invalid primary from blocking legacy adoption.
                if isinstance(exc, UnsupportedCacheSchemaError):
                    raise
                _exit_if_coordinator_memory_exhaustion()
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: Run 1 cache is unavailable during legacy migration at"
                    f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.BackgroundColors.YELLOW}:"
                    f" {exc}{_runtime.Style.RESET_ALL}"
                )  # Report primary validation failure.
        if _runtime.os.path.isfile(backup_path):  # Preserve backup recovery during migration.
            try:  # Read the current backup through production validation.
                backup_df, _ = _runtime.read_validated_cache_file(
                    backup_path, config=config
                )  # Accept only validated backup rows.
            except Exception as exc:  # Keep invalid backup from blocking legacy adoption.
                if isinstance(exc, UnsupportedCacheSchemaError):
                    raise
                _exit_if_coordinator_memory_exhaustion()
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: Run 1 cache backup is unavailable during legacy"
                    f" migration at {_runtime.BackgroundColors.CYAN}{backup_path}{_runtime.BackgroundColors.YELLOW}:"
                    f" {exc}{_runtime.Style.RESET_ALL}"
                )  # Report backup validation failure.

        legacy_frames = []  # Accumulate valid legacy source rows.
        for legacy_path in legacy_paths:  # Read every valid unsuffixed legacy source.
            try:  # Validate legacy rows through the same cache recovery path.
                legacy_df, _ = _runtime.read_validated_cache_file(
                    legacy_path, config=config
                )  # Normalize legacy rows to the current schema.
                legacy_frames.append(legacy_df)  # Retain valid legacy rows for merging.
            except Exception as exc:  # Ignore unusable legacy sources without deleting them.
                if isinstance(exc, UnsupportedCacheSchemaError):
                    raise
                _exit_if_coordinator_memory_exhaustion()
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: Legacy result source is unusable at"
                    f" {_runtime.BackgroundColors.CYAN}{legacy_path}{_runtime.BackgroundColors.YELLOW}:"
                    f" {exc}{_runtime.Style.RESET_ALL}"
                )  # Report the unusable legacy source.
        if not legacy_frames:  # Return when every legacy source was invalid.
            return  # Leave existing run 1 cache unchanged.

        legacy_df = _runtime.prepare_cache_dataframe(
            _runtime.pd.concat(legacy_frames, ignore_index=True), config=config
        )  # Dedupe overlapping legacy sources by canonical identity.
        current_df = (
            _runtime.merge_valid_cache_snapshots(primary_df, backup_df, config=config)[0]
            if primary_df is not None and backup_df is not None
            else (primary_df if primary_df is not None else backup_df)
        )  # Preserve distinct valid rows from both run 1 sources.
        combined_df = (
            legacy_df if current_df is None else _runtime.pd.concat([legacy_df, current_df], ignore_index=True)
        )  # Keep current run 1 rows after legacy rows so they win overlaps.
        combined_df = _runtime.prepare_cache_dataframe(
            combined_df, config=config
        )  # Normalize and dedupe the migration snapshot.
        if current_df is not None and len(combined_df) == len(
            _runtime.prepare_cache_dataframe(current_df, config=config)
        ):  # Skip publication when migration adds no identity.
            return  # Preserve existing run 1 primary without rewriting.
        _runtime.persist_cache_dataframe_atomically(
            cache_path, combined_df, primary_df, backup_df, config=config
        )  # Publish the merged run 1 cache transactionally.
        print(
            f"{_runtime.BackgroundColors.GREEN}[LEGACY MIGRATION] Adopted legacy run 1 rows into"
            f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
        )  # Report non-destructive cache migration.


def load_cache_results(
    csv_path,
    config=None,
    notify_discovery=True,
    *,
    _runtime,
):
    """
    Load cached results from the cache file if it exists.

    :param csv_path: Path to the dataset CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary mapping full resume cache key tuple to result entry
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        cache_path = _runtime.get_cache_file_path(csv_path, config=config)  # Get the primary cache file path.
        backup_path = _runtime.get_cache_backup_path(cache_path)  # Resolve the sibling known-good backup path.
        run_index = _runtime.get_current_experiment_run(config)  # Resolve the active run for cache validation.

        assert_synthetic_namespace(config)
        if run_index == 1:
            legacy = _runtime.get_cache_file_path(csv_path, config=config, experiment_run=1, legacy=True)
            if legacy != cache_path and any(
                _runtime.os.path.isfile(path) for path in (legacy, _runtime.get_cache_backup_path(legacy))
            ):
                _runtime.migrate_cache_storage_for_reference(csv_path, config=config)

        with _runtime.cache_file_lock(  # Hold writer lock because recovery may republish the primary cache.
            cache_path,  # Use the primary path as the synchronization identity.
            exclusive=True,  # Permit durable startup recovery writes.
        ):
            primary_exists = _runtime.os.path.isfile(cache_path)  # Record whether the primary cache is available.
            backup_exists = _runtime.os.path.isfile(backup_path)  # Record whether the backup cache is available.

            if (
                not primary_exists and not backup_exists
            ):  # Follow the established cache-miss behavior when neither file exists.
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}No cache file found at:"
                    f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Output the verbose cache-miss message.
                return reconcile(csv_path, config, _runtime, ResumeCache())

            if notify_discovery and primary_exists:  # Emit primary discovery only for operator-facing resume loads.
                print(
                    f"{_runtime.BackgroundColors.GREEN}Resume cache file found at:"
                    f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
                )  # Print the exact primary cache location.

            primary_df = None  # Hold validated primary rows for union recovery.
            backup_df = None  # Hold validated backup rows for union recovery.
            primary_error = None  # Preserve the primary validation failure for accurate recovery reporting.
            primary_needs_schema_migration = False  # Track old primary cache schema before validation.
            backup_needs_schema_migration = False  # Track old backup cache schema before validation.
            if primary_exists:  # Attempt the primary cache before considering its backup.
                try:  # Read and deserialize the complete primary cache.
                    primary_needs_schema_migration = not _runtime.cache_file_schema_is_current(
                        cache_path, config=config
                    )  # Detect old primary cache schema.
                    primary_df, _ = _runtime.read_validated_cache_file(
                        cache_path, config=config, expected_experiment_run=run_index
                    )  # Validate the primary through production schema and resume logic.
                except (
                    Exception
                ) as exc:  # Preserve corruption, truncation, permission, and schema failures for fallback reporting.
                    if isinstance(exc, UnsupportedCacheSchemaError):
                        raise
                    _exit_if_coordinator_memory_exhaustion()
                    primary_error = exc  # Store the exact primary error without discarding it silently.
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}Warning: Primary cache is unavailable or invalid at"
                        f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.BackgroundColors.YELLOW}:"
                        f" {exc}{_runtime.Style.RESET_ALL}"
                    )  # Report why backup recovery is being attempted.
            else:  # Report a missing primary before backup recovery.
                primary_error = FileNotFoundError(
                    cache_path
                )  # Represent the missing primary accurately in terminal diagnostics.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: Primary cache is missing at"
                    f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.BackgroundColors.YELLOW}; attempting"
                    f" backup recovery.{_runtime.Style.RESET_ALL}"
                )  # Announce the fallback path.

            backup_error = None  # Preserve the backup validation failure when recovery is impossible.
            if backup_exists:  # Attempt recovery only when the sibling backup exists.
                try:  # Read and deserialize the complete backup cache.
                    backup_needs_schema_migration = not _runtime.cache_file_schema_is_current(
                        backup_path, config=config
                    )  # Detect old backup cache schema.
                    backup_df, _ = _runtime.read_validated_cache_file(
                        backup_path, config=config, expected_experiment_run=run_index
                    )  # Validate the backup through the same production path.
                except Exception as exc:  # Preserve the exact backup failure for accurate cache-miss reporting.
                    if isinstance(exc, UnsupportedCacheSchemaError):
                        raise
                    _exit_if_coordinator_memory_exhaustion()
                    backup_error = exc  # Store the exact backup validation failure.
            else:  # Represent an absent backup accurately.
                backup_error = FileNotFoundError(backup_path)  # Store the missing backup condition.

            if (
                primary_df is not None or backup_df is not None
            ):  # Recover every valid identity before reporting a cache miss.
                merged_df, cache_dict = _runtime.merge_valid_cache_snapshots(
                    primary_df, backup_df, config=config, expected_experiment_run=run_index, source_path=cache_path
                )  # Preserve distinct primary and backup rows.
                primary_identity_count = (  # Count trusted primary identities for recovery comparison.
                    len(_runtime.deserialize_cache_dataframe(primary_df))
                    if primary_df is not None
                    else 0  # Use primary rows.
                )
                merged_identity_count = len(cache_dict)  # Count merged identities using the production resume mapping.
                backup_has_recovery_rows = (  # Detect valid backup rows absent from the primary cache.
                    backup_df is not None  # Require a valid backup recovery source.
                    and (primary_df is None or merged_identity_count > primary_identity_count)  # Require backup rows.
                )
                cache_needs_schema_migration = (
                    primary_needs_schema_migration or backup_needs_schema_migration
                )  # Detect validated old cache schema.
                if (
                    backup_has_recovery_rows or cache_needs_schema_migration
                ):  # Promote backup-only identities or persist upgraded schema.
                    _runtime.persist_cache_dataframe_atomically(  # Republish merged cache before resume uses it.
                        cache_path,  # Use the authoritative primary path.
                        merged_df,  # Publish the merged valid snapshot.
                        primary_df,  # Preserve current primary context.
                        backup_df,  # Preserve current backup context.
                        config=config,  # Preserve runtime cache configuration.
                        expected_experiment_run=run_index,  # Preserve run-specific validation.
                    )
                    if (
                        cache_needs_schema_migration and not backup_has_recovery_rows
                    ):  # Report schema-only cache migration.
                        print(
                            f"{_runtime.BackgroundColors.GREEN}[CACHE MIGRATION] Upgraded cache schema:"
                            f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
                        )  # Report durable schema migration.
                    elif primary_df is not None:  # Report backup-only rows merged into a valid but older primary.
                        print(  # Report durable startup recovery.
                            f"{_runtime.BackgroundColors.GREEN}[CACHE RECOVERY] Synchronized "
                            f"{_runtime.BackgroundColors.CYAN}{merged_identity_count - primary_identity_count}"
                            f"{_runtime.BackgroundColors.GREEN} backup-only cached result(s) into primary: "
                            f"{_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
                        )
                    else:  # Report backup recovery for a missing or invalid primary.
                        print(  # Report durable backup promotion.
                            f"{_runtime.BackgroundColors.GREEN}[CACHE RECOVERY] Restored primary cache from valid"
                            f" backup: {_runtime.BackgroundColors.CYAN}{backup_path}{_runtime.Style.RESET_ALL}"
                        )
                if (  # Report backup-only rows after durable recovery.
                    primary_df is not None  # Require a valid original primary.
                    and backup_df is not None  # Require a valid backup contribution.
                    and len(merged_df) > len(primary_df)  # Require merged rows beyond the primary.
                ):
                    print(
                        f"{_runtime.BackgroundColors.GREEN}[CACHE RECOVERY] Merged"
                        f" {_runtime.BackgroundColors.CYAN}{len(merged_df) - len(primary_df)}{
                            _runtime.BackgroundColors.GREEN
                        }"
                        " backup-only cached result(s) from:"
                        f" {_runtime.BackgroundColors.CYAN}{backup_path}{_runtime.Style.RESET_ALL}"
                    )  # Report union recovery.
                elif primary_df is not None:  # Confirm successful primary recovery.
                    print(
                        f"{_runtime.BackgroundColors.GREEN}Loaded cached results from:"
                        f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
                    )  # Confirm successful primary recovery.
                else:  # Confirm backup-only recovery.
                    print(
                        f"{_runtime.BackgroundColors.GREEN}[CACHE RECOVERY] Loaded"
                        f" {_runtime.BackgroundColors.CYAN}{len(cache_dict)}{_runtime.BackgroundColors.GREEN} cached"
                        " result(s) from valid backup:"
                        f" {_runtime.BackgroundColors.CYAN}{backup_path}{_runtime.Style.RESET_ALL}"
                    )  # Clearly report successful backup recovery.
                cache_dict.synthetic_namespace = bool(config.get("stacking", {}).get("_synthetic_source_snapshot"))
                cache_dict.artifact_summaries = [
                    {"path": path, "kind": kind, "valid": len(frame)}
                    for path, kind, frame in (
                        (cache_path, "canonical", primary_df),
                        (backup_path, "canonical_backup", backup_df),
                    )
                    if frame is not None
                ]
                return reconcile(csv_path, config, _runtime, cache_dict)

            for error in (primary_error, backup_error):
                if isinstance(error, OSError) and not isinstance(error, FileNotFoundError):
                    raise error
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: No valid cache data could be recovered. Primary error:"
                f" {primary_error}. Backup error: {backup_error}.{_runtime.Style.RESET_ALL}"
            )  # Report that both recovery sources failed.
            return reconcile(csv_path, config, _runtime, ResumeCache())
    except Exception as e:
        if isinstance(e, UnsupportedCacheSchemaError):
            raise
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def remove_cache_file(
    csv_path,
    config=None,
    *,
    _runtime,
):
    """
    Preserve the run-specific cache file after successful completion.

    :param csv_path: Path to the dataset CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        cache_path = _runtime.get_cache_file_path(csv_path, config=config)  # Get the primary cache file path.
        backup_path = _runtime.get_cache_backup_path(
            cache_path
        )  # Resolve the sibling backup that belongs to the same completed run.

        with _runtime.cache_file_lock(
            cache_path, exclusive=True
        ):  # Serialize with any writer using this run-specific cache path.
            if _runtime.os.path.isfile(cache_path) or _runtime.os.path.isfile(
                backup_path
            ):  # Preserve completed run-specific cache artifacts for future resume.
                print(
                    f"{_runtime.BackgroundColors.GREEN}Run-specific cache preserved:"
                    f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
                )  # Report that result storage remains available.
            else:  # Preserve the established verbose cache-miss behavior.
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}No cache file to preserve at:"
                    f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Report that no primary or backup existed.
        if statistics_enabled(config):
            try:
                refresh_dataset_statistics(csv_path, config, _runtime=_runtime)
            except Exception as exc:
                if isinstance(exc, UnsupportedCacheSchemaError):
                    raise
                # Derived reports cannot invalidate a completed, durable experiment.
                print(f"[CACHE STATISTICS] Report refresh failed: {exc}")
    except Exception as e:
        if isinstance(e, UnsupportedCacheSchemaError):
            raise
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def statistics_enabled(config):
    """Validate the automatic report policy without changing evaluation configuration."""
    settings = config.get("stacking", {}).get("cache_statistics", {"enabled": True})
    if not isinstance(settings, dict) or set(settings) - {"enabled"}:
        raise ValueError("stacking.cache_statistics must contain only enabled")
    enabled = settings.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("stacking.cache_statistics.enabled must be a boolean")
    return enabled


def refresh_dataset_statistics(csv_path, config, *, _runtime):
    """Resolve the existing cache directory and refresh reports without training."""
    cache_path = _runtime.get_cache_file_path(csv_path, config=config)
    result = refresh_cache_statistics(
        cache_path,
        config,
        _runtime.build_cache_identity_from_row,
        _runtime.read_validated_cache_file,
        _runtime.merge_valid_cache_snapshots,
        _runtime.cache_file_lock,
    )
    print(
        f"[CACHE STATISTICS] {result['rows']} observations, {result['configurations']} configurations; "
        f"reports: {result['path']}"
    )
    return result


def sync_cache_file_data(
    cache_file,
    *,
    _runtime,
):
    """
    Flush and synchronize a temporary cache file before replacement.

    :param cache_file: Open writable file object.
    :return: None.
    """

    flush_and_sync(cache_file, os_module=_runtime.os, optional=True)


def sync_cache_parent_directory(
    cache_path,
    *,
    _runtime,
):
    """
    Synchronize the parent directory after an atomic cache replacement when supported.

    :param cache_path: Final cache CSV path.
    :return: None.
    """

    sync_function = getattr(_runtime.os, "fsync", None)  # Resolve the filesystem sync primitive when available.
    if (
        sync_function is None or _runtime.os.name == "nt"
    ):  # Use a guarded no-op on platforms without portable directory sync.
        return  # Return after the file replacement has completed.

    directory = _runtime.os.path.dirname(_runtime.os.path.abspath(cache_path))
    sync_directory(directory, os_module=_runtime.os, sync=sync_function)


def remove_cache_temporary_file(
    temporary_path,
    *,
    _runtime,
):
    """
    Remove one incomplete cache transaction file without masking an earlier failure.

    :param temporary_path: Temporary cache path, or None when no file was staged.
    :return: None.
    """

    if temporary_path is None or not _runtime.os.path.exists(
        temporary_path
    ):  # Ignore absent or already-published temporary paths.
        return  # Return without altering the transaction outcome.

    try:  # Remove the incomplete same-directory transaction file.
        _runtime.os.unlink(temporary_path)  # Delete the temporary cache artifact.
    except OSError:  # Preserve the original persistence failure when cleanup is unavailable.
        pass  # Leave cleanup best-effort without masking the transaction error.


def write_cache_dataframe_temporary(
    cache_path,
    cache_df,
    config,
    purpose,
    expected_experiment_run=None,
    *,
    _runtime,
):
    """
    Serialize and validate one cache DataFrame in a same-directory temporary file.

    :param cache_path: Final cache path whose directory owns the temporary file.
    :param cache_df: Complete cache DataFrame to serialize.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param purpose: Short transaction purpose used in the temporary filename.
    :param expected_experiment_run: Run index encoded by the destination filename.
    :return: Validated temporary cache path.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = _runtime.CONFIG  # Assign the global configuration reference.

    cache_dir = _runtime.os.path.dirname(
        _runtime.os.path.abspath(cache_path)
    )  # Resolve the destination directory for same-filesystem replacement.
    _runtime.os.makedirs(cache_dir, exist_ok=True)  # Ensure the cache directory exists before staging data.
    run_index = (
        _runtime.get_current_experiment_run(config)
        if expected_experiment_run is None
        else _runtime.validate_experiment_runs(expected_experiment_run, "filename experiment_run")
    )  # Resolve expected row run.
    prepared_df = _runtime.prepare_cache_dataframe(
        cache_df, config=config, expected_experiment_run=run_index, source_path=cache_path
    )  # Canonicalize the complete transaction snapshot before serialization.
    temporary_fd, temporary_path = _runtime.tempfile.mkstemp(
        dir=cache_dir, prefix=f".{_runtime.os.path.basename(cache_path)}.{purpose}.", suffix=".tmp"
    )  # Allocate a unique same-directory transaction file.
    temporary_file = None  # Track descriptor ownership during serialization failure handling.

    try:  # Serialize, synchronize, and deserialize the temporary cache before publication.
        temporary_file = _runtime.os.fdopen(
            temporary_fd, "w", encoding="utf-8", newline=""
        )  # Transfer the raw descriptor into a text file object.
        temporary_fd = -1  # Mark the raw descriptor as owned by the text file object.
        with temporary_file:  # Close the temporary file deterministically after synchronization.
            temporary_file.write(
                prepared_df.to_csv(index=False, header=True)
            )  # Serialize the complete canonical cache snapshot.
            _runtime.sync_cache_file_data(temporary_file)  # Flush and synchronize every staged byte before validation.
        validated_df, validated_cache = _runtime.read_validated_cache_file(
            temporary_path, config=config, expected_experiment_run=run_index
        )  # Prove the staged file can be parsed and deserialized.
        expected_identities = [
            (_runtime.build_cache_identity_from_row(row), result_variant(row)) for _, row in prepared_df.iterrows()
        ]  # Build deterministic identities from the authoritative snapshot.
        validated_identities = [
            (_runtime.build_cache_identity_from_row(row), result_variant(row)) for _, row in validated_df.iterrows()
        ]  # Build deterministic identities from the deserialized temporary file.
        if expected_identities != validated_identities or len(validated_cache) != len(
            set(expected_identities)
        ):  # Reject truncation, reordering, duplication, or identity loss.
            raise ValueError(
                "Temporary cache validation did not preserve every resume identity"
            )  # Prevent publication of an inconsistent snapshot.
        return temporary_path  # Return the fully synchronized and validated staging path.
    except Exception:  # Preserve the original staging or validation error.
        if temporary_fd >= 0:  # Close the raw descriptor only when ownership was not transferred.
            try:  # Avoid masking the original persistence error during descriptor cleanup.
                _runtime.os.close(temporary_fd)  # Close the raw temporary descriptor.
            except OSError:  # Ignore an already-closed descriptor.
                pass  # Preserve the original transaction failure.
        _runtime.remove_cache_temporary_file(temporary_path)  # Remove incomplete staged content safely.
        raise  # Surface the original staging or validation error.


def replace_cache_file_atomically(
    temporary_path,
    destination_path,
    *,
    _runtime,
):
    """
    Publish one validated cache transaction file through atomic replacement.

    :param temporary_path: Validated same-directory temporary cache path.
    :param destination_path: Primary or backup cache destination path.
    :return: None.
    """

    _runtime.os.replace(
        temporary_path, destination_path
    )  # Atomically publish the validated cache file on the same filesystem.
    _runtime.sync_cache_parent_directory(destination_path)  # Synchronize the updated directory entry where supported.


def persist_cache_dataframe_atomically(
    cache_path,
    cache_df,
    primary_df,
    backup_df,
    config=None,
    expected_experiment_run=None,
    *,
    _runtime,
):
    """
    Persist one authoritative cache snapshot with transactional backup preservation.

    :param cache_path: Primary cache CSV path.
    :param cache_df: Complete authoritative cache snapshot to publish.
    :param primary_df: Existing validated primary snapshot, or None when unavailable.
    :param backup_df: Existing validated backup snapshot, or None when unavailable.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the destination filename.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = _runtime.CONFIG  # Assign the global configuration reference.

    run_index = (
        _runtime.get_current_experiment_run(config)
        if expected_experiment_run is None
        else _runtime.validate_experiment_runs(expected_experiment_run, "filename experiment_run")
    )  # Resolve expected row run.
    backup_path = _runtime.get_cache_backup_path(cache_path)  # Resolve the sibling known-good backup destination.
    primary_temporary = None  # Track the staged authoritative primary snapshot.
    backup_temporary = None  # Track the staged backup mirror snapshot.
    primary_published = False  # Record whether the authoritative primary commit completed.

    try:  # Stage every required file before publishing the authoritative snapshot.
        primary_temporary = _runtime.write_cache_dataframe_temporary(
            cache_path, cache_df, config, "primary", expected_experiment_run=run_index
        )  # Stage and validate the new authoritative snapshot.
        backup_temporary = _runtime.write_cache_dataframe_temporary(  # Stage backup from the same validated snapshot.
            cache_path,  # Use the primary path for same-directory staging.
            cache_df,  # Mirror the authoritative cache snapshot.
            config,  # Preserve runtime cache configuration.
            "backup",  # Label the staging file purpose.
            expected_experiment_run=run_index,  # Preserve run-specific validation.
        )
        _runtime.replace_cache_file_atomically(
            primary_temporary, cache_path
        )  # Atomically publish the fully validated authoritative cache snapshot.
        primary_temporary = None  # Mark the primary staging path as consumed by atomic replacement.
        primary_published = True  # Record that the authoritative primary now owns the newest committed state.
        _runtime.replace_cache_file_atomically(backup_temporary, backup_path)  # Publish backup after primary commit.
        backup_temporary = None  # Mark the backup staging path as consumed by atomic replacement.
    except Exception as exc:  # Surface publication failures without rolling back a committed primary.
        if isinstance(exc, UnsupportedCacheSchemaError):
            raise
        if primary_published:  # Report any split state caused by backup synchronization failure.
            print(  # Report primary remains authoritative after backup failure.
                f"{_runtime.BackgroundColors.YELLOW}Warning: Cache backup synchronization failed after primary commit"
                f" at {_runtime.BackgroundColors.CYAN}{backup_path}{_runtime.BackgroundColors.YELLOW}:"
                f" {exc}{_runtime.Style.RESET_ALL}"
            )
        raise  # Surface the original write, synchronization, validation, backup, or replacement error.
    finally:  # Remove every unconsumed transaction file after success or failure.
        _runtime.remove_cache_temporary_file(primary_temporary)  # Remove an unpublished primary staging file.
        _runtime.remove_cache_temporary_file(backup_temporary)  # Remove an unpublished backup staging file.


def verify_cache_result_persisted(
    cache_ref_file,
    resume_key,
    config=None,
    *,
    _runtime,
):
    """
    Reload the cache through the production resume path and verify the written identity.

    :param cache_ref_file: Dataset file path used to derive the cache file location.
    :param resume_key: Resume identity expected after persistence.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = _runtime.CONFIG  # Assign the global configuration reference.

    cache_path = _runtime.get_cache_file_path(
        cache_ref_file, config=config
    )  # Resolve authoritative primary destination.
    backup_path = _runtime.get_cache_backup_path(cache_path)  # Resolve the synchronized backup destination.
    run_index = _runtime.get_current_experiment_run(config)  # Resolve the active run for direct artifact validation.

    with _runtime.cache_file_lock(cache_path, exclusive=False):  # Hold a shared lock while validating committed files.
        primary_df, primary_cache = _runtime.read_validated_cache_file(  # Reload the authoritative primary directly.
            cache_path,  # Validate the primary destination.
            config=config,  # Preserve runtime cache configuration.
            expected_experiment_run=run_index,  # Preserve run-specific validation.
        )
        backup_df, backup_cache = _runtime.read_validated_cache_file(  # Reload the synchronized backup directly.
            backup_path,  # Validate the backup destination.
            config=config,  # Preserve runtime cache configuration.
            expected_experiment_run=run_index,  # Preserve run-specific validation.
        )

    if resume_key not in primary_cache:  # Reject persistence that cannot be recovered from the authoritative primary.
        raise RuntimeError(  # Raise a persistence-blocking primary recovery error.
            f"Persisted cache result is not recoverable from primary for identity: {resume_key}"
        )
    if resume_key not in backup_cache:  # Reject persistence that cannot be recovered from the synchronized backup.
        raise RuntimeError(  # Raise a persistence-blocking backup recovery error.
            f"Persisted cache result is not recoverable from backup for identity: {resume_key}"
        )

    primary_identities = {  # Build primary logical identities for synchronization validation.
        (_runtime.build_cache_identity_from_row(row), result_variant(row))
        for _, row in primary_df.iterrows()  # Use the production row identity.
    }
    backup_identities = {  # Build backup logical identities for synchronization validation.
        (_runtime.build_cache_identity_from_row(row), result_variant(row))
        for _, row in backup_df.iterrows()  # Use the production row identity.
    }
    if primary_identities != backup_identities:  # Reject a write that leaves primary and backup divergent.
        raise RuntimeError("Primary and backup cache identities diverged after persistence")  # Raise sync failure.


def persist_cache_result_entry(
    cache_ref_file,
    result_entry,
    cache_dict,
    config=None,
    *,
    _runtime,
):
    """
    Persist one atomic result and register it in the in-memory resume cache.

    :param cache_ref_file: Dataset file path used to derive the cache file location.
    :param result_entry: Fully computed classifier result entry.
    :param cache_dict: Mutable in-memory resume cache keyed by resume identity, or None.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: None.
    """

    if cache_ref_file is None:  # Reject missing cache destination.
        message = "Cache reference file is required to persist a completed result"  # Build persistence error text.
        raise ValueError(message)  # Surface missing cache routing instead of silently omitting the row.

    if config is None:  # Use global configuration when no configuration is provided.
        config = _runtime.CONFIG  # Assign the global configuration reference.

    methods_cfg = config.get("stacking", {}).get("methods", {})  # Read active method toggles for cache metadata.
    result_entry["augmentation_ratio"] = _runtime.resolve_persisted_augmentation_ratio(
        result_entry.get("experiment_mode", "original_only"), result_entry.get("augmentation_ratio", None)
    )  # Persist explicit baseline or augmented ratio metadata.
    result_entry["feature_selection_enabled"] = _runtime.resolve_persisted_feature_selection_enabled(
        result_entry.get("feature_set", ""), methods_cfg.get("feature_selection", True)
    )  # Persist row-level FS context with the temporary row.
    result_entry["hyperparameters_enabled"] = (
        result_entry.get("hyperparameter_mode") == "Optimized Hyperparameters"
    )  # Persist HP boolean derived from explicit HP mode.
    result_entry["data_augmentation_enabled"] = _runtime.resolve_persisted_data_augmentation_enabled(
        result_entry.get("experiment_mode", "original_only"),
        result_entry.get("augmentation_ratio", None),
        result_entry.get("data_augmentation_enabled", False),
    )  # Persist row-level DA context.
    _runtime.validate_cache_result_payload(
        result_entry, config=config
    )  # Validate the complete normalized cache payload before writing.
    resume_key = _runtime.build_cache_identity_from_row(
        result_entry
    )  # Build the same identity used during resume loading.

    try:  # Persist and verify the row before any in-memory cache registration.
        _runtime.save_cache_result_entry(
            cache_ref_file, result_entry, config=config
        )  # Persist the fully computed atomic result immediately.
        _runtime.verify_cache_result_persisted(
            cache_ref_file, resume_key, config=config
        )  # Verify the real resume loader can recover the exact identity.
    except Exception as e:  # If cache persistence or recovery verification fails.
        if isinstance(e, UnsupportedCacheSchemaError):
            raise
        publish_cache_event(_runtime, cache_ref_file, config, resume_key, "persistence_failed")
        print(
            f"{_runtime.BackgroundColors.RED}Failed to persist cache result for identity {resume_key}:"
            f" {e}{_runtime.Style.RESET_ALL}"
        )  # Log the affected atomic identity clearly.
        _runtime.send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Notify through the existing exception reporting path.
        raise  # Propagate the failure so later combinations do not proceed as cached.

    publish_cache_event(_runtime, cache_ref_file, config, resume_key, "persistence_verified")
    if cache_dict is not None:  # Register successful writes for the remainder of the current process.
        register_result(cache_dict, resume_key, result_entry)  # Store the result under its resume identity.


def persist_exported_model_filename(
    cache_ref_file,
    result_entry,
    cache_dict,
    exported_model_path,
    config=None,
    *,
    _runtime,
):
    """
    Persist the exact basename returned by a successful classifier export.

    :param cache_ref_file: Dataset file path used to derive the cache file location.
    :param result_entry: Already-persisted classifier result entry to update.
    :param cache_dict: Mutable in-memory resume cache keyed by result identity, or None.
    :param exported_model_path: Actual classifier artifact path returned by model export.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Persisted classifier artifact basename.
    """

    model_path = _runtime.Path(exported_model_path)  # Preserve the authoritative path returned by model export.
    if not model_path.is_file():  # Require the referenced classifier artifact to exist before recording it.
        raise FileNotFoundError(
            f"Exported classifier artifact is unavailable: {model_path}"
        )  # Reject false artifact references.
    exported_model_filename = model_path.name  # Keep CSV references portable by storing only the exact basename.
    result_entry["exported_model_filename"] = (
        exported_model_filename  # Update the same in-memory result dictionary used by final aggregation.
    )
    _runtime.persist_cache_result_entry(
        cache_ref_file, result_entry, cache_dict, config=config
    )  # Atomically replace the exact cache identity and synchronize its backup.
    return exported_model_filename  # Return the recorded basename for direct validation.


def save_cache_result_entry(
    csv_path,
    result_entry,
    config=None,
    *,
    _runtime,
):
    """
    Atomically merge one result entry into the primary and backup cache files.

    :param csv_path: Path to the dataset CSV file used to derive the cache file path
    :param result_entry: Dictionary containing the classifier evaluation result to persist
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        cache_path = _runtime.get_cache_file_path(
            csv_path, config=config
        )  # Derive cache file path from the dataset file path
        run_index = _runtime.get_current_experiment_run(config)  # Resolve the active run for cache writes.
        assert_synthetic_namespace(config)

        from utils.stacking.cache_migration import SCHEMA_VERSION

        result_entry["cache_schema_version"] = SCHEMA_VERSION
        flat_rows = _runtime.flatten_and_serialize_results(
            [result_entry]
        )  # Flatten and serialize entry using same pipeline as final results
        if not flat_rows:  # If serialization produced no rows
            raise ValueError("Cache serialization produced no rows")

        row_dict = flat_rows[0]  # Extract the single flattened row dictionary
        if "Hardware" not in row_dict:
            from utils.run_metadata import current_hardware

            row_dict["Hardware"] = current_hardware()
        row_df = _runtime.prepare_cache_dataframe(
            _runtime.pd.DataFrame([row_dict]), config=config, expected_experiment_run=run_index, source_path=cache_path
        )  # Normalize the new row to the canonical cache schema

        if metadata(result_entry) is None:
            normalized = next(iter(_runtime.deserialize_cache_dataframe(row_df).values()))
            result_entry["cache_provenance"] = computed_provenance(normalized, config)
            row_df["cache_provenance"] = _runtime.json.dumps(
                result_entry["cache_provenance"], sort_keys=True, allow_nan=False
            )

        try:  # Merge and persist under one lock spanning the complete read-modify-write transaction.
            with _runtime.cache_file_lock(
                cache_path, exclusive=True
            ):  # Prevent stale snapshots and concurrent replacement across threads and processes.
                backup_path = _runtime.get_cache_backup_path(cache_path)  # Resolve the sibling known-good backup path.
                primary_df = None  # Track validated primary content separately from backup content.
                backup_df = None  # Track validated backup content separately from primary content.
                primary_error = None  # Preserve primary validation failure for accurate write recovery logging.
                backup_error = None  # Preserve backup validation failure for accurate write recovery logging.

                if _runtime.os.path.isfile(
                    cache_path
                ):  # Validate the existing primary before it can influence the backup.
                    try:  # Read and deserialize the existing primary cache.
                        primary_df, _ = _runtime.read_validated_cache_file(
                            cache_path, config=config, expected_experiment_run=run_index
                        )  # Accept only fully validated primary content.
                    except Exception as exc:  # Exclude corrupt, truncated, unreadable, or invalid primary content.
                        if isinstance(exc, UnsupportedCacheSchemaError):
                            raise
                        _exit_if_coordinator_memory_exhaustion()
                        primary_error = exc  # Preserve the exact primary validation failure.

                if _runtime.os.path.isfile(backup_path):  # Validate the existing backup independently from the primary.
                    try:  # Read and deserialize the existing backup cache.
                        backup_df, _ = _runtime.read_validated_cache_file(
                            backup_path, config=config, expected_experiment_run=run_index
                        )  # Accept only fully validated backup content.
                    except Exception as exc:  # Exclude invalid backup content from authoritative merging and rollback.
                        if isinstance(exc, UnsupportedCacheSchemaError):
                            raise
                        _exit_if_coordinator_memory_exhaustion()
                        backup_error = exc  # Preserve the exact backup validation failure.

                if (
                    primary_df is not None or backup_df is not None
                ):  # Recover every valid existing entry before adding the new result.
                    existing_df, _ = _runtime.merge_valid_cache_snapshots(
                        primary_df, backup_df, config=config, expected_experiment_run=run_index, source_path=cache_path
                    )  # Preserve distinct primary and backup rows under the write lock.
                    if primary_df is None and backup_df is not None:  # Report writer-side backup recovery clearly.
                        print(
                            f"{_runtime.BackgroundColors.GREEN}[CACHE RECOVERY] Merging new result with valid backup"
                            " after primary failure:"
                            f" {_runtime.BackgroundColors.CYAN}{backup_path}{_runtime.Style.RESET_ALL}"
                        )  # Report writer-side backup recovery clearly.
                    elif (
                        primary_df is not None and backup_df is not None and len(existing_df) > len(primary_df)
                    ):  # Report backup-only rows merged under the write lock.
                        print(
                            f"{_runtime.BackgroundColors.GREEN}[CACHE RECOVERY] Merging new result with"
                            f" {_runtime.BackgroundColors.CYAN}{len(existing_df) - len(primary_df)}{
                                _runtime.BackgroundColors.GREEN
                            }"
                            " backup-only cached result(s):"
                            f" {_runtime.BackgroundColors.CYAN}{backup_path}{_runtime.Style.RESET_ALL}"
                        )  # Report writer-side union recovery clearly.
                else:  # Follow cache-miss behavior when neither source is valid.
                    for error in (primary_error, backup_error):
                        if isinstance(error, OSError):
                            raise error
                    existing_df = _runtime.pd.DataFrame(
                        columns=_runtime.get_cache_results_csv_columns(config)
                    )  # Start a new canonical cache snapshot.
                    if (
                        primary_error is not None or backup_error is not None
                    ):  # Report invalid existing artifacts without claiming successful recovery.
                        print(
                            f"{_runtime.BackgroundColors.YELLOW}Warning: Starting a new cache because no valid existing"
                            f" cache could be recovered. Primary error: {primary_error}. Backup error:"
                            f" {backup_error}.{_runtime.Style.RESET_ALL}"
                        )  # Log both validation outcomes accurately.

                if metadata(result_entry).get("status") == "legacy_trusted" and not existing_df.empty:
                    incoming = next(iter(_runtime.deserialize_cache_dataframe(row_df).values()))
                    existing_df = existing_df.loc[
                        ~existing_df.apply(
                            lambda row: (metadata(row) is None or metadata(row)["status"] == "historical")
                            and base_identity(row) == base_identity(incoming)
                            and result_variant(row)[-1] == result_variant(incoming)[-1],
                            axis=1,
                        )
                    ]
                compatible_na_dtypes = {  # Map missing row columns to populated cache dtypes.
                    column: existing_df[column].dtype  # Retain populated cache dtype.
                    for column in row_df.columns  # Visit canonical schema columns.
                    if column in existing_df and row_df[column].isna().all() and existing_df[column].notna().any()
                }  # Complete dtype mapping.
                row_df = row_df.astype(compatible_na_dtypes, errors="ignore")  # Align missing dtypes.
                combined_df = (
                    row_df.copy() if existing_df.empty else _runtime.pd.concat([existing_df, row_df], ignore_index=True)
                )  # Merge the new atomic result with the latest locked authoritative snapshot.
                combined_df = _runtime.prepare_cache_dataframe(
                    combined_df, config=config, expected_experiment_run=run_index, source_path=cache_path
                )  # Normalize, deduplicate, and order the complete merged cache.
                _runtime.persist_cache_dataframe_atomically(
                    cache_path, combined_df, primary_df, backup_df, config=config, expected_experiment_run=run_index
                )  # Publish primary and backup through the centralized transaction path.
        except Exception as e:  # If any cache write operation fails
            if isinstance(e, UnsupportedCacheSchemaError):
                raise
            _exit_if_coordinator_memory_exhaustion()
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Failed to save result to cache"
                f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.BackgroundColors.YELLOW}:"
                f" {e}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log cache write failure before propagating the exception
            raise  # Propagate cache write failure so completed atomic results are not treated as safely persisted
    except Exception as e:  # Catch any unexpected errors in the cache saving process
        if isinstance(e, UnsupportedCacheSchemaError):
            raise
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))  # Log the error message for debugging
        _runtime.send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send the exception details via Telegram for monitoring
        raise  # Re-raise the exception to allow upstream handling if necessary


def persist_final_results_dataframe_atomically(
    final_path,
    result_df,
    primary_df,
    backup_df,
    config=None,
    expected_experiment_run=None,
    *,
    _runtime,
):
    """
    Persist one final-result snapshot with transactional backup preservation.

    :param final_path: Destination final-result CSV path.
    :param result_df: Complete final-result snapshot to publish.
    :param primary_df: Existing validated primary snapshot, or None.
    :param backup_df: Existing validated backup snapshot, or None.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the destination filename.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established configuration fallback.
    run_index = (
        _runtime.get_current_experiment_run(config)
        if expected_experiment_run is None
        else _runtime.validate_experiment_runs(expected_experiment_run, "filename experiment_run")
    )  # Resolve expected row run.
    backup_path = _runtime.get_cache_backup_path(final_path)  # Reuse the established sibling backup naming convention.
    backup_existed = _runtime.os.path.isfile(backup_path)  # Record whether rollback must preserve a prior backup.
    primary_temporary = None  # Track the staged primary snapshot.
    backup_temporary = None  # Track the staged backup snapshot.
    rollback_temporary = None  # Track the saved prior backup snapshot.
    backup_published = False  # Record whether backup rollback may be required.
    try:  # Stage every file before replacing recoverable destinations.
        primary_temporary = _runtime.write_final_results_dataframe_temporary(
            final_path, result_df, config, run_index, "primary"
        )  # Stage and validate the primary final snapshot.
        backup_candidate = (
            primary_df if primary_df is not None else result_df
        )  # Preserve a valid prior primary, otherwise mirror the authoritative snapshot.
        if backup_df is not None:  # Preserve the previous known-good backup before replacing it.
            rollback_temporary = _runtime.write_final_results_dataframe_temporary(
                final_path, backup_df, config, run_index, "rollback"
            )  # Stage rollback content.
        backup_temporary = _runtime.write_final_results_dataframe_temporary(
            final_path, backup_candidate, config, run_index, "backup"
        )  # Stage the intended backup content.
        _runtime.replace_cache_file_atomically(
            backup_temporary, backup_path
        )  # Publish the backup before replacing the primary.
        backup_temporary = None  # Mark backup staging as consumed.
        backup_published = True  # Record that rollback may be needed.
        _runtime.replace_cache_file_atomically(
            primary_temporary, final_path
        )  # Publish the normalized final result atomically.
        primary_temporary = None  # Mark primary staging as consumed.
    except Exception:  # Roll back backup publication and surface the original failure.
        if backup_published:  # Restore the prior backup state when this transaction changed it.
            try:  # Keep rollback degradation from masking the primary failure.
                if rollback_temporary is not None:  # Restore the saved prior backup.
                    _runtime.replace_cache_file_atomically(
                        rollback_temporary, backup_path
                    )  # Publish rollback backup content.
                    rollback_temporary = None  # Mark rollback staging as consumed.
                elif not backup_existed and _runtime.os.path.isfile(backup_path):  # Restore first-write absence.
                    _runtime.os.unlink(backup_path)  # Remove the backup created by the failed transaction.
                    _runtime.sync_cache_parent_directory(backup_path)  # Synchronize removal metadata where supported.
            except Exception as rollback_error:  # Report rollback degradation explicitly.
                if isinstance(rollback_error, UnsupportedCacheSchemaError):
                    raise
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: Final-result backup rollback could not restore the"
                    " pre-transaction state at"
                    f" {_runtime.BackgroundColors.CYAN}{backup_path}{_runtime.BackgroundColors.YELLOW}:"
                    f" {rollback_error}{_runtime.Style.RESET_ALL}"
                )  # Report recoverability degradation.
        raise  # Surface the original persistence error.
    finally:  # Remove every unconsumed transaction file.
        _runtime.remove_cache_temporary_file(primary_temporary)  # Remove unpublished primary staging.
        _runtime.remove_cache_temporary_file(backup_temporary)  # Remove unpublished backup staging.
        _runtime.remove_cache_temporary_file(rollback_temporary)  # Remove unused rollback staging.
