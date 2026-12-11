"""Experiment-run storage discovery and legacy migration.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from typing import Any


def migrate_legacy_final_results_file_for_run(csv_path, config=None, *, _runtime):
    """
    Copy an unsuffixed final-result CSV into the run 1 filename when needed.

    :param csv_path: Dataset file or directory identity used for output placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established configuration fallback.
    if _runtime.get_current_experiment_run(config) != 1:  # Legacy unsuffixed rows represent run 1 only.
        return  # Leave later run files untouched.
    legacy_path = _runtime.get_stacking_results_file_path(
        csv_path, config=config, experiment_run=1, legacy=True
    )  # Resolve the old unsuffixed final path.
    run_path = _runtime.get_stacking_results_file_path(
        csv_path, config=config, experiment_run=1, legacy=False
    )  # Resolve the new run 1 final path.
    if (
        legacy_path == run_path or not legacy_path.is_file() or run_path.is_file()
    ):  # Copy only when the legacy file is the sole final result source.
        return  # Preserve existing run 1 and unrelated files.
    _runtime.os.makedirs(run_path.parent, exist_ok=True)  # Ensure the target directory exists before staging the copy.
    temporary_path = None  # Track the staged copy path for cleanup on failure.
    try:  # Stage, synchronize, and publish the migrated final CSV atomically.
        temporary_fd, temporary_path = _runtime.tempfile.mkstemp(
            dir=str(run_path.parent), prefix=f".{run_path.name}.legacy.", suffix=".tmp"
        )  # Allocate a same-directory migration file.
        with (
            _runtime.os.fdopen(temporary_fd, "wb") as temporary_file,
            open(legacy_path, "rb") as legacy_file,
        ):  # Open source and target streams.
            _runtime.shutil.copyfileobj(
                legacy_file, temporary_file
            )  # Copy the exact legacy bytes into the staged file.
            _runtime.sync_cache_file_data(temporary_file)  # Synchronize migrated bytes before publication.
        _runtime.replace_cache_file_atomically(
            temporary_path, str(run_path)
        )  # Publish the migrated run 1 final file atomically.
        temporary_path = None  # Mark the staged file as consumed.
        print(
            f"{_runtime.BackgroundColors.GREEN}[LEGACY MIGRATION] Copied final results"
            f" {_runtime.BackgroundColors.CYAN}{legacy_path}{_runtime.BackgroundColors.GREEN} ->"
            f" {_runtime.BackgroundColors.CYAN}{run_path}{_runtime.Style.RESET_ALL}"
        )  # Report non-destructive final migration.
    finally:  # Remove any unconsumed migration staging file.
        _runtime.remove_cache_temporary_file(temporary_path)  # Remove a failed migration temporary file.


def parse_result_storage_run_index(file_path, legacy_path, *, _runtime):
    """
    Parse the run index encoded by one result-storage filename.

    :param file_path: Cache or final-result CSV path.
    :param legacy_path: Unsuffixed legacy CSV path for the same dataset and storage kind.
    :return: One-based run index encoded by the filename.
    """

    path_name = _runtime.Path(str(file_path)).name  # Read the current result-storage filename.
    legacy_name = _runtime.Path(str(legacy_path)).name  # Read the matching unsuffixed filename.
    if path_name == legacy_name:  # Treat the original unsuffixed file as run 1.
        return 1  # Return the legacy run index.
    candidate_name = (
        path_name[:-4] if path_name.endswith(".bak") else path_name
    )  # Remove the existing backup suffix before filename parsing.
    legacy_file = _runtime.Path(legacy_name)  # Parse the configured legacy filename once.
    pattern = (  # Build the exact run-specific filename pattern.
        rf"{_runtime.re.escape(legacy_file.stem)}_Run_(\d+){_runtime.re.escape(legacy_file.suffix)}"
    )
    match = _runtime.re.fullmatch(
        pattern, candidate_name
    )  # Match only files that belong to this dataset and storage kind.
    if match is None:  # Reject unrelated filenames in the relevant output directory.
        raise ValueError(
            f"Result-storage filename does not match expected run pattern: {path_name}"
        )  # Surface the unexpected filename.
    return _runtime.validate_experiment_runs(
        _runtime.parse_persisted_experiment_run_value(match.group(1), "filename experiment_run"),
        "filename experiment_run",
    )  # Return the validated filename run.


def discover_result_storage_files(legacy_path, *, _runtime):
    """
    Discover legacy and run-specific result-storage CSV files.

    :param legacy_path: Unsuffixed legacy CSV path for one dataset and storage kind.
    :return: Existing matching primary or backup paths with run index and legacy marker.
    """

    legacy_file = _runtime.Path(str(legacy_path))  # Normalize the configured unsuffixed path.
    discovered = []  # Accumulate matching files only.
    legacy_backup = _runtime.Path(
        _runtime.get_cache_backup_path(str(legacy_file))
    )  # Resolve the matching legacy backup file.
    if legacy_file.is_file():  # Include the unsuffixed legacy source when present.
        discovered.append((legacy_file, 1, True))  # Record legacy input as run 1.
    if legacy_backup.is_file():  # Include backup-only legacy storage as active run 1 input.
        discovered.append((legacy_backup, 1, True))  # Record legacy backup input as run 1.
    if legacy_file.parent.is_dir():  # Scan only the relevant output directory.
        for candidate in legacy_file.parent.iterdir():  # Inspect sibling files for run-specific names.
            candidate_name = (
                candidate.name[:-4] if candidate.name.endswith(".bak") else candidate.name
            )  # Parse backups by their primary CSV name.
            if (
                not candidate.is_file()
                or candidate.name in {legacy_file.name, legacy_backup.name}
                or not candidate_name.endswith(legacy_file.suffix)
            ):  # Skip nonfiles, legacy inputs, and nonmatching siblings.
                continue  # Move to the next sibling.
            try:  # Keep discovery restricted to exact matching run-specific filenames.
                run_index = _runtime.parse_result_storage_run_index(
                    str(candidate), str(legacy_file)
                )  # Parse the run encoded in this filename.
            except ValueError:  # Ignore unrelated CSVs in the same output directory.
                continue  # Move to the next sibling.
            discovered.append((candidate, run_index, False))  # Record one run-specific result-storage file.
    discovered.sort(key=lambda item: (item[1], item[2], item[0].name))  # Keep deterministic migration order.
    return discovered  # Return every relevant existing primary CSV.


def strip_cache_artifact_suffix(filename, *, _runtime):
    """
    Strip cache artifact suffixes used by primary, backup, and lock files.

    :param filename: Cache artifact filename.
    :return: Primary CSV filename text.
    """

    candidate_name = str(filename)  # Normalize the filename input to text.
    for suffix in (".bak", ".lock"):  # Remove known cache artifact suffixes only.
        if candidate_name.endswith(suffix):  # Detect one supported artifact suffix.
            candidate_name = candidate_name[: -len(suffix)]  # Remove the matched suffix.
    return candidate_name  # Return the primary CSV-style filename.


def parse_cache_artifact_run_index(file_path, legacy_path, *, _runtime):
    """
    Parse the run index encoded by one cache artifact filename.

    :param file_path: Cache primary, backup, or lock path.
    :param legacy_path: Unsuffixed legacy cache CSV path for the same dataset.
    :return: One-based run index, or None for unrelated artifacts.
    """

    path_name = _runtime.strip_cache_artifact_suffix(
        _runtime.Path(str(file_path)).name
    )  # Normalize primary, backup, and lock filenames.
    legacy_name = _runtime.Path(str(legacy_path)).name  # Read the matching unsuffixed cache filename.
    if path_name == legacy_name:  # Treat the unsuffixed legacy artifact as run 1.
        return 1  # Return legacy run index.
    legacy_file = _runtime.Path(legacy_name)  # Parse the configured legacy filename once.
    pattern = (  # Build the exact run-specific filename pattern.
        rf"{_runtime.re.escape(legacy_file.stem)}_Run_(\d+){_runtime.re.escape(legacy_file.suffix)}"
    )
    match = _runtime.re.fullmatch(pattern, path_name)  # Match only cache artifacts for this dataset identity.
    if match is None:  # Ignore unrelated files in the cache directory.
        return None  # Return no run index for unrelated names.
    return _runtime.validate_experiment_runs(
        _runtime.parse_persisted_experiment_run_value(match.group(1), "filename experiment_run"),
        "filename experiment_run",
    )  # Return the validated filename run.


def discover_cache_artifact_run_numbers(csv_path, config=None, *, _runtime):
    """
    Discover cache run numbers from primary, backup, and lock artifacts.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: Sorted run numbers discovered from cache artifacts.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established global fallback.
    legacy_path = _runtime.Path(
        _runtime.get_cache_file_path(csv_path, config=config, experiment_run=1, legacy=True)
    )  # Resolve the unsuffixed cache filename for matching.
    cache_directory = legacy_path.parent  # Resolve the cache artifact directory.
    run_numbers = set()  # Accumulate unique run numbers from all artifact kinds.
    if not cache_directory.is_dir():  # Return no runs when the cache directory does not exist.
        return []  # Return an empty ordered list.
    for candidate in cache_directory.iterdir():  # Inspect every sibling artifact once.
        if not candidate.is_file():  # Ignore directories and other nonfile entries.
            continue  # Move to the next sibling.
        run_index = _runtime.parse_cache_artifact_run_index(
            str(candidate), str(legacy_path)
        )  # Parse this cache artifact if it belongs to the dataset.
        if run_index is not None:  # Keep only matching cache artifact names.
            run_numbers.add(run_index)  # Record the discovered run number.
    return sorted(run_numbers)  # Return deterministic ascending run numbers.


def resolve_cached_rerun_target_runs(csv_paths, requested_count, config=None, max_cached_experiments=None, *, _runtime):
    """
    Resolve target cache run indices for canonical cached experiment coverage.

    :param csv_paths: Dataset file or directory identities used for cache placement.
    :param requested_count: Requested total run count.
    :param config: Runtime configuration dictionary.
    :param max_cached_experiments: Optional maximum logical cached run count.
    :return: Sorted run numbers to reconcile or generate.
    """

    target_run_count = _runtime.validate_cached_rerun_count(requested_count)  # Resolve requested total run coverage.
    if max_cached_experiments is not None:  # Apply the configured cached-run ceiling.
        target_run_count = min(target_run_count, max_cached_experiments)  # Cap target runs.
    return list(range(1, target_run_count + 1))  # Return every target run index exactly once.


def emit_cached_rerun_limit_message(current_count, max_count, *, _runtime):
    """
    Emit the cached-rerun maximum completion message.

    :param current_count: Current logical cached run count.
    :param max_count: Configured maximum logical cached run count.
    :return: None.
    """

    message = (  # Build operator-facing completion text.
        f"Maximum cached experiment runs reached: {current_count}/{max_count}. No additional cached reruns will be"
        " created."
    )
    print(
        f"{_runtime.BackgroundColors.GREEN}[RERUN CACHE] {message}{_runtime.Style.RESET_ALL}"
    )  # Emit console completion message.
    _runtime.send_telegram_message(
        _runtime.TELEGRAM_BOT, [f"[RERUN CACHE] {message}"]
    )  # Reuse existing Telegram notification path.


def resolve_cached_rerun_runs(csv_path, config=None, *, _runtime):
    """
    Resolve source and destination run numbers for cache-driven rerun mode.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: Tuple of source run and destination run.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established global fallback.
    source_cache, source_runs = _runtime.load_cached_rerun_source_cache(
        csv_path, config=config
    )  # Load all valid historical source rows before allocating a destination.
    source_run = max(source_runs) if source_runs else 0  # Report the newest valid contributing source run.
    if not source_cache or source_run < 1:  # Require recoverable source rows for compatibility callers.
        raise ValueError(
            f"No recoverable cached results found for rerun mode: {csv_path}"
        )  # Fail before destination writes.
    destination_run = _runtime.resolve_cached_rerun_destination_run(
        csv_path, config=config
    )  # Allocate after the highest existing artifact number.
    return source_run, destination_run  # Return resolved source and destination runs.


def load_cached_rerun_source_cache(csv_path, config=None, *, _runtime):
    """
    Load latest valid cached rows across all discovered source runs.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: Tuple of latest cached rows by identity and contributing run numbers.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established global fallback.
    run_numbers = _runtime.discover_cache_artifact_run_numbers(
        csv_path, config=config
    )  # Discover every allocated cache run artifact.
    if not run_numbers:  # Require at least one historical source artifact.
        raise FileNotFoundError(
            f"No cache run artifacts found for rerun mode: {csv_path}"
        )  # Surface missing source cache explicitly.
    source_cache: dict[tuple, dict] = {}  # Accumulate latest valid rows by persisted rerun identity.
    source_runs: list[int] = []  # Track runs that contributed recoverable rows.
    for run_number in run_numbers:  # Load historical runs from oldest to newest.
        run_config = _runtime.build_experiment_run_config(
            config, run_number
        )  # Build run-specific config for production recovery.
        run_cache = _runtime.load_cache_results(
            csv_path, config=run_config, notify_discovery=True
        )  # Recover primary and backup rows through existing cache logic.
        if not run_cache:  # Ignore allocated runs with no recoverable rows.
            continue  # Move to the next discovered run.
        for result_entry in run_cache.values():  # Apply this run's recovered row order.
            cache_identity = _runtime.build_cached_rerun_identity_from_row(
                result_entry
            )  # Preserve only exact persisted rerun duplicates across runs.
            source_cache.pop(cache_identity, None)  # Remove older duplicate identity before storing newer metadata.
            source_cache[cache_identity] = (
                result_entry  # Let newer valid rows supply ordering metadata for duplicate identities.
            )
        source_runs.append(run_number)  # Record one valid contributing source run.
    if not source_cache:  # Reject rerun mode when artifacts contain no usable experiment rows.
        raise ValueError(
            f"No recoverable cached results found for rerun mode: {csv_path}"
        )  # Fail before destination writes.
    return source_cache, source_runs  # Return latest rows and contributing run numbers.


def resolve_cached_rerun_destination_run(csv_path, config=None, *, _runtime):
    """
    Resolve the next destination run number for cache-driven rerun mode.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: Next available destination run number.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established global fallback.
    target_run = config.get("stacking", {}).get("cached_rerun_target_run", None)  # Read fixed rerun target.
    if target_run is not None:  # Preserve partial target runs instead of allocating past them.
        return _runtime.validate_experiment_runs(
            target_run, "stacking.cached_rerun_target_run"
        )  # Return validated target run.
    run_numbers = _runtime.discover_cache_artifact_run_numbers(
        csv_path, config=config
    )  # Discover every allocated cache artifact.
    if not run_numbers:  # Require a source cache allocation before rerun mode.
        raise FileNotFoundError(
            f"No cache run artifacts found for rerun mode: {csv_path}"
        )  # Surface missing source cache explicitly.
    destination_run = max(run_numbers) + 1  # Allocate immediately after the highest existing artifact number.
    destination_path = _runtime.get_cache_file_path(
        csv_path, config=config, experiment_run=destination_run, legacy=False
    )  # Resolve destination primary path.
    destination_conflicts = [
        destination_path,
        _runtime.get_cache_backup_path(destination_path),
        _runtime.get_cache_lock_path(destination_path),
    ]  # Include all destination artifact paths.
    existing_conflicts = [
        path for path in destination_conflicts if _runtime.os.path.exists(path)
    ]  # Detect unexpected destination collisions.
    if existing_conflicts:  # Prevent overwrite or reuse of an existing destination run.
        raise FileExistsError(
            f"Rerun destination cache run {destination_run} already has artifacts: {existing_conflicts}"
        )  # Surface collision before execution.
    return destination_run  # Return the safe destination run number.


def resolve_cached_rerun_f1_score(result_entry, *, _runtime):
    """
    Resolve cached F1 score used for cache-driven rerun ordering.

    :param result_entry: Cached result entry loaded through the production cache reader.
    :return: Finite cached F1 score.
    """

    f1_value = _runtime.resolve_result_metric_float(
        result_entry, "weighted_f1_score"
    )  # Read canonical weighted F1 with legacy f1_score fallback.
    if f1_value is None:  # Reject missing, malformed, and non-finite F1 values.
        raise ValueError(
            f"Cached result has invalid weighted_f1_score for rerun ordering: {result_entry.get('model_name')}"
        )  # Surface bad source-cache metrics.
    return f1_value  # Return finite F1 score.


def build_cached_rerun_evaluation_plan(
    evaluation_plan,
    source_cache,
    tasks,
    attack_types_combined,
    require_all=False,
    ordering_cache=None,
    destination_cache=None,
    *,
    _runtime,
):
    """
    Build a rerun plan from cached entries ordered by descending cached F1.

    :param evaluation_plan: Current generated runtime combinations.
    :param source_cache: Read-only source cache loaded through production recovery.
    :param tasks: Current generated task descriptors.
    :param attack_types_combined: Combined attack scope, or None.
    :param require_all: Whether every generated combination must exist in the source cache.
    :param ordering_cache: Optional complete prior-run cache used only for F1 scheduling.
    :param destination_cache: Optional destination-run cache used only for completed-identity suppression.
    :return: Tuple of rerun evaluation plan and skip-summary metadata.
    """

    return _runtime.runtime_planning.build_cached_rerun_evaluation_plan(
        evaluation_plan,
        source_cache,
        tasks,
        attack_types_combined,
        require_all,
        ordering_cache,
        destination_cache,
        build_cached_rerun_identity_from_row=_runtime.build_cached_rerun_identity_from_row,
        find_cached_rerun_result=_runtime.find_cached_rerun_result,
        resolve_cached_rerun_f1_score=_runtime.resolve_cached_rerun_f1_score,
    )


def migrate_cache_storage_for_reference(csv_path, config=None, *, _runtime):
    """
    Normalize cache CSV files for one dataset reference before planning.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established configuration fallback.
    legacy_path = _runtime.Path(
        _runtime.get_cache_file_path(csv_path, config=config, experiment_run=1, legacy=True)
    )  # Resolve the old unsuffixed cache path.
    discovered = _runtime.discover_result_storage_files(
        str(legacy_path)
    )  # Discover relevant legacy and run-specific cache files.
    grouped_runs = sorted(
        {run_index for _, run_index, _ in discovered}
    )  # Resolve every run with existing cache storage.
    for run_index in grouped_runs:  # Normalize each run-specific cache independently.
        target_path = _runtime.Path(
            _runtime.get_cache_file_path(csv_path, config=config, experiment_run=run_index, legacy=False)
        )  # Resolve the destination run-specific cache.
        backup_path = _runtime.Path(
            _runtime.get_cache_backup_path(str(target_path))
        )  # Resolve the destination backup cache.
        source_paths = []  # Accumulate sources in recovery precedence order.
        legacy_backup = _runtime.Path(
            _runtime.get_cache_backup_path(str(legacy_path))
        )  # Resolve the optional legacy backup source.
        if run_index == 1 and legacy_path.is_file():  # Include the unsuffixed cache only as run 1.
            source_paths.append(legacy_path)  # Read legacy cache before current run storage.
        if run_index == 1 and legacy_backup.is_file():  # Include legacy backup even when the legacy primary is missing.
            source_paths.append(legacy_backup)  # Read legacy backup before run-specific storage.
        if backup_path.is_file():  # Include existing run-specific backup before primary.
            source_paths.append(backup_path)  # Preserve backup recovery semantics.
        if target_path.is_file():  # Include existing run-specific primary last.
            source_paths.append(target_path)  # Let primary rows win duplicate identities.
        source_frames = []  # Accumulate valid normalized sources.
        primary_df = None  # Track the validated target primary.
        backup_df = None  # Track the validated target backup.
        with _runtime.cache_file_lock(
            str(target_path), exclusive=True
        ):  # Serialize migration with writers for this run.
            for source_path in source_paths:  # Read every source under the target lock.
                try:  # Validate each source through the production cache reader.
                    source_df, _ = _runtime.read_validated_cache_file(
                        str(source_path), config=config, expected_experiment_run=run_index
                    )  # Normalize missing run columns from the filename.
                except Exception as exc:  # Exclude unusable or conflicting files from the merge.
                    _exit_if_coordinator_memory_exhaustion()
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}Warning: Cache migration skipped unusable source"
                        f" {_runtime.BackgroundColors.CYAN}{source_path}{_runtime.BackgroundColors.YELLOW}:"
                        f" {exc}{_runtime.Style.RESET_ALL}"
                    )  # Report the exact source failure.
                    continue  # Continue with remaining recovery sources.
                if source_path == target_path:  # Remember the valid primary for backup preservation.
                    primary_df = source_df  # Store validated primary rows.
                elif source_path == backup_path:  # Remember the valid backup for rollback preservation.
                    backup_df = source_df  # Store validated backup rows.
                source_frames.append(source_df)  # Retain valid rows for merging.
            if not source_frames:  # Leave storage untouched when no valid source exists.
                continue  # Move to the next run.
            merged_df = _runtime.prepare_cache_dataframe(
                _runtime.pd.concat(source_frames, ignore_index=True), config=config, expected_experiment_run=run_index
            )  # Merge and dedupe by canonical identity.
            recovered_count = 0  # Keep artifact recovery absent when historical model recovery is disabled.
            if config.get("stacking", {}).get("model_recovery", False):  # Gate artifact recovery at its boundary.
                artifact_root = target_path.parent  # Resolve run cache artifact directory.
                merged_df, recovered_count = (
                    _runtime.backfill_saved_evaluation_metrics(  # Recover historical artifacts.
                        merged_df, artifact_root
                    )
                )
            if recovered_count:  # Report successful cache-row artifact recovery.
                message = f"[ARTIFACT RECOVERY] Recovered {recovered_count} cache row(s): "  # Build message.
                output = f"{_runtime.BackgroundColors.GREEN}{message}{_runtime.BackgroundColors.CYAN}"  # Add colors.
                output += f"{target_path}{_runtime.Style.RESET_ALL}"  # Add target path.
                print(output)  # Report count.
            storage_is_current = (  # Detect a fully synchronized canonical cache without mutating it.
                primary_df is not None  # Require validated primary content.
                and backup_df is not None  # Require validated backup content.
                and _runtime.cache_file_schema_is_current(
                    str(target_path), config=config
                )  # Require canonical primary columns.
                and _runtime.cache_file_schema_is_current(
                    str(backup_path), config=config
                )  # Require canonical backup columns.
                and primary_df.reset_index(drop=True).equals(  # Require authoritative primary content.
                    merged_df.reset_index(drop=True)  # Compare normalized authoritative rows.
                )  # Finish primary content comparison.
                and backup_df.reset_index(drop=True).equals(  # Require synchronized backup content.
                    merged_df.reset_index(drop=True)  # Compare normalized authoritative rows.
                )  # Finish backup content comparison.
            )  # Finish canonical cache state comparison.
            if storage_is_current:  # Keep repeated migration byte-stable once primary and backup are canonical mirrors.
                continue  # Skip unnecessary atomic replacement.
            _runtime.persist_cache_dataframe_atomically(
                str(target_path), merged_df, primary_df, backup_df, config=config, expected_experiment_run=run_index
            )  # Publish normalized cache and backup atomically.
            print(
                f"{_runtime.BackgroundColors.GREEN}[STARTUP MIGRATION] Normalized cache results for run {run_index}:"
                f" {_runtime.BackgroundColors.CYAN}{target_path}{_runtime.Style.RESET_ALL}"
            )  # Report cache migration.


def migrate_final_storage_for_reference(csv_path, config=None, *, _runtime):
    """
    Normalize final-result CSV files for one dataset reference before planning.

    :param csv_path: Dataset file or directory identity used for final-result placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established configuration fallback.
    legacy_path = _runtime.get_stacking_results_file_path(
        csv_path, config=config, experiment_run=1, legacy=True
    )  # Resolve the old unsuffixed final-result path.
    discovered = _runtime.discover_result_storage_files(
        str(legacy_path)
    )  # Discover relevant legacy and run-specific final files.
    grouped_runs = sorted(
        {run_index for _, run_index, _ in discovered}
    )  # Resolve every run with existing final-result storage.
    for run_index in grouped_runs:  # Normalize each run-specific final file independently.
        target_path = _runtime.get_stacking_results_file_path(
            csv_path, config=config, experiment_run=run_index, legacy=False
        )  # Resolve the destination run-specific final file.
        backup_path = _runtime.Path(
            _runtime.get_cache_backup_path(str(target_path))
        )  # Resolve the final-result backup path.
        source_paths = []  # Accumulate sources in recovery precedence order.
        legacy_backup = _runtime.Path(
            _runtime.get_cache_backup_path(str(legacy_path))
        )  # Resolve the optional legacy final backup source.
        if run_index == 1 and legacy_path.is_file():  # Include the unsuffixed final only as run 1.
            source_paths.append(legacy_path)  # Read legacy final before current run storage.
        if run_index == 1 and legacy_backup.is_file():  # Include legacy backup even when the legacy primary is missing.
            source_paths.append(legacy_backup)  # Read legacy backup before run-specific storage.
        if backup_path.is_file():  # Include existing run-specific backup before primary.
            source_paths.append(backup_path)  # Preserve backup recovery semantics.
        if target_path.is_file():  # Include existing run-specific primary last.
            source_paths.append(target_path)  # Let primary rows win duplicate identities.
        source_frames = []  # Accumulate valid normalized final sources.
        primary_df = None  # Track the validated target primary.
        backup_df = None  # Track the validated target backup.
        with _runtime.cache_file_lock(
            str(target_path), exclusive=True
        ):  # Serialize migration with final writers for this run.
            for source_path in source_paths:  # Read every source under the target lock.
                try:  # Validate each source through the final-result reader.
                    source_df = _runtime.read_validated_final_results_file(
                        str(source_path), config=config, expected_experiment_run=run_index
                    )  # Normalize missing run columns from the filename.
                except Exception as exc:  # Exclude unusable or conflicting files from the merge.
                    _exit_if_coordinator_memory_exhaustion()
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}Warning: Final-result migration skipped unusable source"
                        f" {_runtime.BackgroundColors.CYAN}{source_path}{_runtime.BackgroundColors.YELLOW}:"
                        f" {exc}{_runtime.Style.RESET_ALL}"
                    )  # Report the exact source failure.
                    continue  # Continue with remaining recovery sources.
                if source_path == target_path:  # Remember the valid primary for backup preservation.
                    primary_df = source_df  # Store validated primary rows.
                elif source_path == backup_path:  # Remember the valid backup for rollback preservation.
                    backup_df = source_df  # Store validated backup rows.
                source_frames.append(source_df)  # Retain valid rows for merging.
            if not source_frames:  # Leave storage untouched when no valid source exists.
                continue  # Move to the next run.
            merged_df = _runtime.normalize_final_results_dataframe(
                _runtime.pd.concat(source_frames, ignore_index=True), config, run_index, str(target_path)
            )  # Merge and dedupe final rows by canonical identity.
            recovered_count = 0  # Keep artifact recovery absent when historical model recovery is disabled.
            if config.get("stacking", {}).get("model_recovery", False):  # Gate artifact recovery at its boundary.
                cache_path = _runtime.get_cache_file_path(  # Resolve run-specific cache store.
                    csv_path,
                    config=config,
                    experiment_run=run_index,
                    legacy=False,  # Use exact result reference and run.
                )  # Finish cache path resolution.
                artifact_root = _runtime.Path(cache_path).parent  # Resolve scientific artifact directory.
                merged_df, recovered_count = (
                    _runtime.backfill_saved_evaluation_metrics(  # Recover historical artifacts.
                        merged_df, artifact_root
                    )
                )
            if recovered_count:  # Report successful final-row artifact recovery.
                message = f"[ARTIFACT RECOVERY] Recovered {recovered_count} final row(s): "  # Build message.
                output = f"{_runtime.BackgroundColors.GREEN}{message}{_runtime.BackgroundColors.CYAN}"  # Add colors.
                output += f"{target_path}{_runtime.Style.RESET_ALL}"  # Add target path.
                print(output)  # Report count.
            final_columns = _runtime.get_stacking_results_csv_columns(
                config
            )  # Resolve canonical final-result order once.
            primary_is_current = (  # Preserve authoritative canonical primary content when merge adds nothing.
                primary_df is not None  # Require validated primary content.
                and _runtime.result_file_schema_is_current(  # Require canonical primary columns.
                    str(target_path), final_columns, allow_additional_columns=True  # Inspect the primary header.
                )  # Finish primary schema comparison.
                and primary_df.reset_index(drop=True).equals(  # Require unchanged authoritative content.
                    merged_df.reset_index(drop=True)  # Compare normalized authoritative rows.
                )  # Finish authoritative content comparison.
            )  # Finish primary state comparison.
            backup_schema_is_current = (  # Require migrated backup columns before idempotent skip.
                backup_df is not None  # Require validated backup content.
                and _runtime.result_file_schema_is_current(  # Require canonical backup columns.
                    str(backup_path), final_columns, allow_additional_columns=True  # Inspect the backup header.
                )  # Finish backup schema comparison.
            )  # Finish backup schema comparison.
            if primary_is_current and backup_schema_is_current:  # Preserve byte-stable rolling final storage.
                continue  # Skip unnecessary atomic replacement.
            _runtime.persist_final_results_dataframe_atomically(
                str(target_path), merged_df, primary_df, backup_df, config=config, expected_experiment_run=run_index
            )  # Publish normalized final and backup atomically.
            print(
                f"{_runtime.BackgroundColors.GREEN}[STARTUP MIGRATION] Normalized final results for run {run_index}:"
                f" {_runtime.BackgroundColors.CYAN}{target_path}{_runtime.Style.RESET_ALL}"
            )  # Report final-result migration.


def migrate_result_storage_files_for_reference(csv_path, config=None, *, _runtime):
    """
    Normalize cache and final-result CSV files for one dataset reference.

    :param csv_path: Dataset file or directory identity used for result placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established configuration fallback.
    _runtime.migrate_cache_storage_for_reference(
        csv_path, config=config
    )  # Normalize cache storage before cache lookup.
    _runtime.migrate_final_storage_for_reference(
        csv_path, config=config
    )  # Normalize final-result storage before final publication.


def migrate_experiment_result_files_for_startup(input_path, files_to_process, execution_mode, config=None, *, _runtime):
    """
    Normalize active experiment result files before scheduling begins.

    :param input_path: Dataset path currently being processed.
    :param files_to_process: Ordered dataset files selected for the active execution.
    :param execution_mode: Resolved execution mode.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve established configuration fallback.
    references: list[Any] = []  # Accumulate dataset references relevant to this execution mode.
    if execution_mode in ("both", "separate_files"):  # Include every separate-file result store used by this execution.
        references.extend(
            (str(file_path), config) for file_path in files_to_process
        )  # Add file-scoped cache and final stores.
    if (
        execution_mode in ("both", "combined_files") and files_to_process
    ):  # Include the combined directory result store used by this execution.
        combined_reference = _runtime.resolve_combined_files_dataset_identity(files_to_process).rstrip(
            "/"
        )  # Derive the combined result reference before planning.
        combined_config = _runtime.copy.deepcopy(config)  # Isolate the combined final filename override.
        combined_stacking_config = dict(combined_config.get("stacking", {}))  # Copy stacking settings for the override.
        combined_stacking_config["results_filename"] = combined_stacking_config.get(
            "combined_files_results_filename", "Stacking_Classifiers_CombinedFiles_Results.csv"
        )  # Use the combined final CSV base.
        combined_config["stacking"] = combined_stacking_config  # Store the isolated combined stacking config.
        references.append((combined_reference, combined_config))  # Add combined cache and final stores.
    for reference_path, reference_config in references:  # Normalize every active storage reference once.
        _runtime.migrate_result_storage_files_for_reference(
            reference_path, config=reference_config
        )  # Complete migration before any plan construction.
