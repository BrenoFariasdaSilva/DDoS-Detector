"""Cache storage implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from collections import OrderedDict
from typing import BinaryIO
from pathlib import Path
from threading import RLock
import copy

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from utils.stacking.cache_identity import (
    coalesce_cache,
    register_result,
    result_variant,
    validated_rows,
)
from utils.stacking.cache_schema import (
    CACHE_SCHEMA_VERSION,
    InvalidCacheRecordError,
    UnsupportedCacheSchemaError,
    cache_columns,
    read_csv_rows,
)
from utils.filesystem_sync import flush_and_sync, sync_directory
from utils.stacking.dashboard_events import publish_cache_event
from utils.stacking.statistics_export import refresh_cache_statistics
from utils.stacking.canonical_cache import reconcile
from utils.stacking.planning import plan_identity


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
    lock_file: BinaryIO | None = None  # Track the lock file object for reliable release.
    file_lock_acquired = False  # Track successful operating-system lock acquisition separately from file opening.

    try:  # Acquire the operating-system lock and yield protected access.
        lock_path = _runtime.get_cache_lock_path(cache_path)  # Resolve the sibling synchronization file.
        if exclusive:
            _runtime.os.makedirs(_runtime.os.path.dirname(_runtime.os.path.abspath(lock_path)), exist_ok=True)
            lock_file = open(lock_path, "a+b")
        else:
            try:
                lock_file = open(lock_path, "rb")
            except FileNotFoundError:
                lock_file = None
            if lock_file is None:
                yield None
                return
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
        cache_columns(config),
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


def _read_validated_cache_file(cache_path, config, expected_experiment_run, *, _runtime):
    """Decode one exact-format snapshot into stored fields and resume entries."""
    columns = cache_columns(config)
    run = (
        _runtime.get_current_experiment_run(config)
        if expected_experiment_run is None
        else _runtime.validate_experiment_runs(expected_experiment_run, "filename experiment_run")
    )
    with open(cache_path, encoding="utf-8-sig", newline="") as stream:
        records = [[value if value != "" else None for value in row] for row in read_csv_rows(stream, cache_path)]
    if not records:
        raise ValueError(f"Cache file contains no result rows: {cache_path}")
    frame = _runtime.pd.DataFrame(records, columns=list(columns))
    validated_rows(frame, run, _runtime, cache_path)
    prepared = _runtime.deduplicate_cache_dataframe(frame)
    rows = _runtime.deserialize_cache_dataframe(prepared)
    prepared.attrs["cache_source_counts"] = {
        "read": len(frame),
        "valid": len(frame),
        "invalid": 0,
        "duplicates": len(frame) - len(prepared),
    }
    return prepared, rows


def prepare_cache_dataframe(df, config=None, expected_experiment_run=None, source_path="cache dataframe", *, _runtime):
    """Project completed in-memory result rows onto the fixed storage fields."""
    config = _runtime.CONFIG if config is None else config
    columns = cache_columns(config)
    result = df.reindex(columns=list(columns))
    return _runtime.deduplicate_cache_dataframe(result)


def read_cache_pair(primary_path, config, run, read_snapshot):
    """Inspect the primary and its sibling backup under the caller's single run lock."""
    source_paths = ((Path(primary_path), "canonical"), (Path(f"{primary_path}.bak"), "canonical_backup"))
    snapshots, failures = {}, {}
    for path, kind in source_paths:
        try:
            snapshots[kind] = (path, *read_snapshot(str(path), config=config, expected_experiment_run=run))
        except FileNotFoundError:
            continue
        except (UnsupportedCacheSchemaError, InvalidCacheRecordError):
            raise
        except MemoryError:
            _exit_if_coordinator_memory_exhaustion()
            raise
        except (OSError, ValueError) as error:
            failures[kind] = (path, error)
    if failures and not snapshots:
        _, failure = next(iter(failures.values()))
        raise failure
    return snapshots, failures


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

    frames = [frame for frame in (primary_df, backup_df) if frame is not None]
    if not frames:  # Reject callers that have no validated cache content.
        raise ValueError("No valid cache snapshots were supplied")  # Surface invalid recovery state.
    combined = _runtime.pd.DataFrame.from_records(
        [row for frame in frames for row in frame.to_dict("records")], columns=list(cache_columns(config))
    )
    merged_df = _runtime.deduplicate_cache_dataframe(
        combined
    )  # Normalize and deduplicate the union of valid cache rows.
    merged_cache = _runtime.deserialize_cache_dataframe(
        merged_df
    )  # Build the same resume mapping used by cache recovery.
    if not merged_cache:  # Reject a union that cannot recover any experiment identity.
        raise ValueError(
            "Merged cache snapshots produced no recoverable result entries"
        )  # Surface invalid recovery state.
    return merged_df, merged_cache  # Return merged rows and resume entries.


def load_cache_results(csv_path, config=None, notify_discovery=True, *, _runtime):
    """Read saved configurations without modifying cache files."""
    active = config if config is not None else _runtime.CONFIG
    cache = reconcile(csv_path, active, _runtime)
    cache.synthetic_scope = getattr(active, "synthetic_scope", None)
    if cache.conflicts:
        raise InvalidCacheRecordError(f"Conflicting completed cache measurements for {csv_path}")
    return cache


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
        if isinstance(e, (UnsupportedCacheSchemaError, InvalidCacheRecordError)):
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
    from utils.stacking.synthetic_cache import attach

    attach(result_entry, config)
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
        if isinstance(e, (UnsupportedCacheSchemaError, InvalidCacheRecordError)):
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


def prepare_cache_order(reference, plan, mode, attacks, config, runtime):
    """Bind the unfiltered plan once, before scheduling or dispatching workers."""
    config["stacking"]["_cache_plan_positions"] = {
        plan_identity(item, mode, attacks, runtime.build_resume_cache_key): index for index, item in enumerate(plan)
    }
    path = runtime.get_cache_file_path(reference, config=config)
    run = runtime.get_current_experiment_run(config)
    status = "empty"
    if runtime.os.path.isfile(path) or runtime.os.path.isfile(runtime.get_cache_backup_path(path)):
        status = _merge_and_publish(reference, path, run, config, runtime)
    runtime.verbose_output(f"[CACHE ORDER] Run {run}: {status}", config=config)


def _merge_and_publish(reference, path, run, config, runtime, new_row=None):
    """Reconcile and order the latest snapshots under the same lock as publication."""
    with runtime.cache_file_lock(path, exclusive=True):
        snapshots, failures = read_cache_pair(path, config, run, runtime.read_validated_cache_file)
        for source, error in failures.values():
            print(f"[CACHE RECOVERY] Using the valid sibling of {source}: {error}")
        primary = snapshots["canonical"][1] if "canonical" in snapshots else None
        backup = snapshots["canonical_backup"][1] if "canonical_backup" in snapshots else None
        if snapshots:
            frame, cache = runtime.merge_valid_cache_snapshots(
                primary, backup, config=config, expected_experiment_run=run, source_path=path
            )
            if new_row is not None:
                frame = runtime.deduplicate_cache_dataframe(
                    runtime.pd.DataFrame.from_records(
                        [*frame.to_dict("records"), *new_row.to_dict("records")], columns=list(cache_columns(config))
                    )
                )
        elif new_row is None:
            return "empty"
        else:
            frame = new_row
        if new_row is not None:
            cache = runtime.deserialize_cache_dataframe(frame)
        if coalesce_cache(cache).conflicts:
            raise InvalidCacheRecordError(f"Conflicting completed cache measurements for {path}")

        positions = config.get("stacking", {}).get("_cache_plan_positions")
        status = "unverified" if len(frame) else "empty"
        if positions and len(frame):
            dataset = runtime.os.path.abspath(reference)

            def order(row):
                identity = runtime.build_cache_identity_from_row(row)
                rank = positions.get(identity) if runtime.os.path.abspath(row["dataset"]) == dataset else None
                return (len(positions) if rank is None else rank, identity, result_variant(row)[:-1])

            keys = [order(row) for row in frame.to_dict("records")]
            indices = sorted(range(len(keys)), key=keys.__getitem__)
            if new_row is None:
                status = "reordered" if any(i != j for i, j in enumerate(indices)) else "already ordered"
            frame = frame.iloc[indices].reset_index(drop=True)
        if new_row is None and frame.equals(primary) and frame.equals(backup):
            return status
        runtime.persist_cache_dataframe_atomically(
            path, frame, primary, backup, config=config, expected_experiment_run=run
        )
        return "reconciled" if status == "already ordered" else status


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

        flat_rows = _runtime.flatten_and_serialize_results(
            [result_entry]
        )  # Flatten and serialize entry using same pipeline as final results
        if not flat_rows:  # If serialization produced no rows
            raise ValueError("Cache serialization produced no rows")

        row_dict = flat_rows[0]
        row_dict.setdefault("cache_schema_version", CACHE_SCHEMA_VERSION)
        if "Hardware" not in row_dict:
            from utils.run_metadata import current_hardware

            row_dict["Hardware"] = current_hardware()
        row_df = _runtime.prepare_cache_dataframe(
            _runtime.pd.DataFrame([row_dict]), config=config, expected_experiment_run=run_index, source_path=cache_path
        )  # Normalize the new row to the canonical cache schema

        try:  # Merge and persist under one lock spanning the complete read-modify-write transaction.
            _merge_and_publish(csv_path, cache_path, run_index, config, _runtime, row_df)
        except Exception as e:  # If any cache write operation fails
            if isinstance(e, (UnsupportedCacheSchemaError, InvalidCacheRecordError)):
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
        if isinstance(e, (UnsupportedCacheSchemaError, InvalidCacheRecordError)):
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

    # Observe the committed primary only after the entire rollback boundary.
    from utils import provenance

    if provenance.enabled():
        provenance.record_output(final_path)
