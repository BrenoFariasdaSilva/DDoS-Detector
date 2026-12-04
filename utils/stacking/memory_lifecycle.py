"""Memory lifecycle implementation for stacking.

The structural runtime interface lists only the collaborators used by this
domain. The entry point remains their owner; lookups stay live so callbacks,
mutable process state, and tests retain their existing semantics.
"""

from collections.abc import Callable
from typing import Any, Protocol


class MemoryLifecycleRuntime(Protocol):
    """Structural contract for live domain collaborators."""

    BackgroundColors: Any
    CONFIG: Any
    FEATURE_SOURCE_TEMP_DIRS: Any
    MEMORY_WATCHER_FINALIZED: Any
    MEMORY_WATCHER_PHASE_STATE_PATH: Any
    MEMORY_WATCHER_PROCESS: Any
    MEMORY_WATCHER_RUN_DIR: Any
    MEMORY_WATCHER_TRACEMALLOC_PREVIOUS: Any
    Path: Any
    Style: Any
    __file__: Any
    allocate_matrix: Any
    build_array_memory_metadata: Callable[..., Any]
    cleanup_stale_feature_source_directories: Callable[..., Any]
    close_feature_source_memmap: Callable[..., Any]
    create_memory_watcher_run_directory: Callable[..., Any]
    datetime: Any
    gc: Any
    get_array_nbytes: Callable[..., Any]
    get_memory_watcher_config: Callable[..., Any]
    get_stacking_output_dir: Callable[..., Any]
    hashlib: Any
    memory_watcher_enabled: Callable[..., Any]
    np: Any
    os: Any
    platform: Any
    psutil: Any
    re: Any
    resolve_feature_source_spill_base_directory: Callable[..., Any]
    sanitize_memory_watcher_value: Callable[..., Any]
    shutil: Any
    spill_array_to_memmap: Callable[..., Any]
    subprocess: Any
    sys: Any
    tempfile: Any
    tracemalloc: Any
    uuid: Any
    verbose_output: Callable[..., Any]
    write_memory_phase_event: Callable[..., Any]
    MEMORY_WATCHER_EVENT_COUNTER: Any
    build_memory_phase_metadata: Callable[..., Any]
    json: Any
    write_memory_tracemalloc_report: Callable[..., Any]


def get_memory_watcher_config(
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Resolve the memory watcher configuration with safe defaults.

    :param config: Runtime configuration dictionary.
    :return: Memory watcher configuration dictionary.
    """

    if config is None:  # Use global configuration when none is provided
        config = _runtime.CONFIG  # Read global configuration
    default_cfg = {
        "enabled": False,
        "sample_interval_seconds": 2,
        "system_memory_threshold_percent": 90,
        "process_rss_threshold_gb": None,
        "capture_process_tree": True,
        "capture_gpu": False,
        "capture_tracemalloc": False,
        "tracemalloc_frame_depth": 25,
        "output_directory": "Logs/Memory_Watch",
        "keep_watcher_after_target_exit_seconds": 5,
    }  # Define watcher defaults
    runtime_cfg = (
        config.get("memory_watcher", {}) if isinstance(config, dict) else {}
    )  # Read configured watcher section
    if isinstance(runtime_cfg, dict):  # Merge configured watcher values
        default_cfg.update(runtime_cfg)  # Apply runtime watcher overrides
    return default_cfg  # Return resolved watcher configuration


def memory_watcher_enabled(
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Return whether the memory watcher is enabled.

    :param config: Runtime configuration dictionary.
    :return: True when the watcher is enabled.
    """

    cfg = _runtime.get_memory_watcher_config(config)  # Read resolved watcher configuration
    return bool(cfg.get("enabled", False))  # Return enabled state


def sanitize_memory_watcher_value(
    value,
    depth,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Convert values into compact JSON-safe metadata for the watcher state file.

    :param value: Value to normalize.
    :param depth: Current recursion depth.
    :return: JSON-safe compact value.
    """

    if depth > 4:  # Bound nested metadata depth
        return str(value)  # Return string representation at depth limit
    if value is None or isinstance(value, (str, int, float, bool)):  # Preserve simple JSON scalars
        return value  # Return scalar unchanged
    if isinstance(value, _runtime.Path):  # Normalize pathlib paths
        return str(value)  # Return path string
    if isinstance(value, _runtime.np.generic):  # Normalize NumPy scalar values
        return value.item()  # Return Python scalar value
    if isinstance(value, (list, tuple, set)):  # Normalize bounded sequences
        return [
            _runtime.sanitize_memory_watcher_value(item, depth + 1) for item in list(value)[:60]
        ]  # Return compact list metadata
    if isinstance(value, dict):  # Normalize bounded mappings
        return {
            str(k): _runtime.sanitize_memory_watcher_value(v, depth + 1) for k, v in list(value.items())[:80]
        }  # Return compact mapping metadata
    return str(value)  # Return safe string representation


def write_memory_tracemalloc_report(
    phase,
    event_id,
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Write a concise tracemalloc report for selected phase boundaries.

    :param phase: Phase name.
    :param event_id: Phase event sequence number.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    try:  # Keep tracemalloc failures diagnostic-only
        cfg = _runtime.get_memory_watcher_config(config)  # Read watcher configuration
        phases = {
            "startup",
            "watcher_started",
            "before_classifier_fit",
            "after_classifier_fit",
            "after_prediction_and_metrics",
            "before_cache_persist",
            "after_cache_persist",
            "before_explainability_schedule",
            "after_explainability_schedule",
            "before_memory_cleanup",
            "after_memory_cleanup",
            "memory_error",
            "model_error",
            "final_export",
            "normal_completion",
            "abnormal_completion",
        }  # Define snapshot phase boundaries
        if not cfg.get("capture_tracemalloc", False):  # Skip when tracemalloc mode is disabled
            return  # Leave without report
        if phase not in phases:  # Limit snapshots to selected phase boundaries
            return  # Leave without report
        if not _runtime.tracemalloc.is_tracing():  # Skip when tracing was not started
            return  # Leave without report
        run_dir = cfg.get("run_directory") or _runtime.MEMORY_WATCHER_RUN_DIR  # Resolve watcher run directory
        if not run_dir:  # Skip when no output directory is available
            return  # Leave without report
        snapshot = _runtime.tracemalloc.take_snapshot()  # Capture Python allocation snapshot
        safe_phase = _runtime.re.sub(r"[^A-Za-z0-9_.-]+", "_", phase)  # Normalize phase for filename
        report_path = _runtime.os.path.join(
            run_dir, f"tracemalloc_{event_id:06d}_{safe_phase}.txt"
        )  # Resolve report path
        previous_snapshot = _runtime.MEMORY_WATCHER_TRACEMALLOC_PREVIOUS  # Read previous snapshot
        stats = (
            snapshot.compare_to(previous_snapshot, "lineno")[:20]
            if previous_snapshot is not None
            else snapshot.statistics("lineno")[:20]
        )  # Build concise allocation stats
        with open(report_path, "w", encoding="utf-8") as file_obj:  # Write report file
            file_obj.write(f"phase={phase}\nevent_id={event_id}\ntimestamp={
                    _runtime.datetime.datetime.now(_runtime.datetime.timezone.utc).isoformat()
                }\n")  # Write report header
            file_obj.write(
                "Limitation: tracemalloc primarily explains Python-level allocations and may not explain native NumPy"
                " or scikit-learn allocations.\n"
            )  # Write tracemalloc limitation
            for stat in stats:  # Write top allocation rows
                file_obj.write(f"{stat}\n")  # Write allocation stat row
        _runtime.MEMORY_WATCHER_TRACEMALLOC_PREVIOUS = snapshot  # Store snapshot for next diff
    except Exception as exc:  # Keep training alive if tracemalloc fails
        try:  # Best-effort warning output
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Tracemalloc report failed for phase {phase}:"
                f" {exc}{_runtime.Style.RESET_ALL}"
            )  # Log tracemalloc failure
        except Exception:  # Ignore logging failure
            pass  # Continue training


def create_memory_watcher_run_directory(
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Create a unique watcher output directory.

    :param config: Runtime configuration dictionary.
    :return: Absolute run directory path or None.
    """

    try:  # Keep directory creation best-effort
        cfg = _runtime.get_memory_watcher_config(config)  # Read watcher configuration
        project_root = _runtime.Path(_runtime.__file__).resolve().parent  # Resolve repository root for this script
        output_directory = cfg.get("output_directory", "Logs/Memory_Watch")  # Read configured output directory
        base_dir = (
            _runtime.Path(output_directory)
            if _runtime.os.path.isabs(str(output_directory))
            else project_root / str(output_directory)
        )  # Resolve project-relative output directory
        base_dir.mkdir(parents=True, exist_ok=True)  # Ensure base output directory exists
        for _ in range(100):  # Try bounded collision-resistant names
            # Build unique run identifier
            run_id = f"{_runtime.datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{
                _runtime.os.getpid()
            }_{_runtime.uuid.uuid4().hex[:8]}"
            run_dir = base_dir / run_id  # Resolve run directory
            try:  # Attempt exclusive directory creation
                run_dir.mkdir(parents=False, exist_ok=False)  # Create run directory without overwrite
                if isinstance(config, dict):  # Store resolved watcher paths in runtime config
                    config.setdefault("memory_watcher", {})["run_id"] = run_id  # Store watcher run id
                    config.setdefault("memory_watcher", {})["run_directory"] = str(
                        run_dir
                    )  # Store watcher run directory
                    config.setdefault("memory_watcher", {})["phase_state_path"] = str(
                        run_dir / "phase_state.json"
                    )  # Store phase-state file path
                return str(run_dir)  # Return unique run directory
            except FileExistsError:  # Retry on rare name collision
                continue  # Generate another run id
        raise RuntimeError("Unable to create a unique memory watcher run directory")  # Raise after bounded attempts
    except Exception as exc:  # Keep pipeline alive when diagnostics cannot start
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to create memory watcher directory:"
            f" {exc}{_runtime.Style.RESET_ALL}"
        )  # Log directory creation failure
        return None  # Signal unavailable watcher directory


def start_memory_watcher(
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Start exactly one independent memory watcher process for this top-level run.

    :param config: Runtime configuration dictionary.
    :return: Watcher process object or None.
    """

    try:  # Keep watcher startup best-effort
        if not _runtime.memory_watcher_enabled(config):  # Skip startup when watcher is disabled
            return None  # Return without watcher
        if _runtime.MEMORY_WATCHER_PROCESS is not None:  # Prevent duplicate watcher sidecars
            return _runtime.MEMORY_WATCHER_PROCESS  # Return existing watcher process
        cfg = _runtime.get_memory_watcher_config(config)  # Read watcher configuration
        run_dir = _runtime.create_memory_watcher_run_directory(config)  # Create unique watcher run directory
        if not run_dir:  # Abort watcher startup when directory creation failed
            return None  # Return without watcher
        phase_state_path = _runtime.get_memory_watcher_config(config).get("phase_state_path") or _runtime.os.path.join(
            run_dir, "phase_state.json"
        )  # Resolve phase-state file path
        _runtime.MEMORY_WATCHER_RUN_DIR = run_dir  # Store watcher run directory globally
        _runtime.MEMORY_WATCHER_PHASE_STATE_PATH = phase_state_path  # Store phase-state path globally
        _runtime.MEMORY_WATCHER_FINALIZED = False  # Reset terminal event state for this run
        _runtime.MEMORY_WATCHER_TRACEMALLOC_PREVIOUS = None  # Reset tracemalloc diff state for this run
        if cfg.get("capture_tracemalloc", False):  # Start tracemalloc only when explicitly enabled
            try:  # Keep tracemalloc startup best-effort
                frame_depth = int(cfg.get("tracemalloc_frame_depth", 25) or 25)  # Resolve frame depth
                if not _runtime.tracemalloc.is_tracing():  # Start tracing only once
                    _runtime.tracemalloc.start(frame_depth)  # Start Python allocation tracing
            except Exception as exc:  # Preserve training when tracemalloc cannot start
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to start tracemalloc:"
                    f" {exc}{_runtime.Style.RESET_ALL}"
                )  # Log tracemalloc startup failure
        _runtime.write_memory_phase_event(
            "startup", config=config, event_outcome="started"
        )  # Publish startup phase before watcher launch
        watcher_path = (
            _runtime.Path(_runtime.__file__).resolve().parent / "Scripts" / "memory_watcher.py"
        )  # Resolve authoritative watcher script path
        if not watcher_path.exists():  # Abort when watcher script is missing
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Memory watcher script not found:"
                f" {watcher_path}{_runtime.Style.RESET_ALL}"
            )  # Log missing watcher script
            return None  # Return without watcher
        target_process = _runtime.psutil.Process(_runtime.os.getpid())  # Resolve current process identity
        target_create_time = float(target_process.create_time())  # Read target creation timestamp
        command = [
            _runtime.sys.executable,
            str(watcher_path),
            "--target-pid",
            str(_runtime.os.getpid()),
            "--target-create-time",
            str(target_create_time),
            "--run-dir",
            run_dir,
            "--phase-state-path",
            phase_state_path,
            "--sample-interval-seconds",
            str(cfg.get("sample_interval_seconds", 2)),
            "--system-memory-threshold-percent",
            str(cfg.get("system_memory_threshold_percent", 90)),
            "--keep-after-target-exit-seconds",
            str(cfg.get("keep_watcher_after_target_exit_seconds", 5)),
        ]  # Build watcher command without target script name
        if cfg.get("process_rss_threshold_gb") is not None:  # Add optional process RSS threshold
            command.extend(
                ["--process-rss-threshold-gb", str(cfg.get("process_rss_threshold_gb"))]
            )  # Add process RSS threshold arguments
        if cfg.get("capture_process_tree", True):  # Add process-tree capture flag
            command.append("--capture-process-tree")  # Enable recursive child process rows
        if cfg.get("capture_gpu", False):
            command.append("--capture-gpu")
        if cfg.get("capture_tracemalloc", False):  # Add tracemalloc mode flag for summary parity
            command.append("--capture-tracemalloc")  # Mark tracemalloc mode in watcher summary
        popen_kwargs = {
            "stdout": _runtime.subprocess.DEVNULL,
            "stderr": _runtime.subprocess.DEVNULL,
            "stdin": _runtime.subprocess.DEVNULL,
            "cwd": str(_runtime.Path(_runtime.__file__).resolve().parent),
            "close_fds": True,
        }  # Build detached process settings
        windows_fallback_creationflags = None  # Track fallback Windows flags when breakaway is rejected
        if _runtime.platform.system() == "Windows":  # Use Windows process-group flags when available
            windows_base_flags = getattr(_runtime.subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                _runtime.subprocess, "DETACHED_PROCESS", 0
            )  # Build baseline detached Windows flags
            windows_breakaway_flag = getattr(
                _runtime.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0
            )  # Read optional job-breakaway flag
            popen_kwargs["creationflags"] = (
                windows_base_flags | windows_breakaway_flag
            )  # Request detached Windows watcher process with job breakaway when available
            windows_fallback_creationflags = windows_base_flags  # Store fallback flags without job breakaway
        else:  # Use POSIX session isolation when available
            popen_kwargs["start_new_session"] = True  # Request separate session for watcher process
        try:  # Launch watcher with preferred detachment settings
            _runtime.MEMORY_WATCHER_PROCESS = _runtime.subprocess.Popen(
                command, **popen_kwargs
            )  # Launch watcher without waiting
        except OSError:  # Retry Windows launch if job breakaway is unavailable
            if (
                _runtime.platform.system() == "Windows" and windows_fallback_creationflags is not None
            ):  # Use fallback Windows flags only on Windows
                popen_kwargs["creationflags"] = (
                    windows_fallback_creationflags  # Remove job-breakaway flag for fallback launch
                )
                _runtime.MEMORY_WATCHER_PROCESS = _runtime.subprocess.Popen(
                    command, **popen_kwargs
                )  # Launch watcher with baseline detached flags
            else:  # Re-raise non-Windows launch failures
                raise  # Preserve original startup failure behavior
        _runtime.write_memory_phase_event(
            "watcher_started",
            config=config,
            watcher_pid=_runtime.MEMORY_WATCHER_PROCESS.pid,
            watcher_command_program=_runtime.os.path.basename(str(watcher_path)),
            watcher_arguments_contain_target_script=any("stacking.py" in str(part) for part in command),
            event_outcome="started",
        )  # Publish watcher-started phase
        print(
            f"{_runtime.BackgroundColors.GREEN}[DEBUG] Memory watcher enabled. Output directory:"
            f" {_runtime.BackgroundColors.CYAN}{run_dir}{_runtime.Style.RESET_ALL}"
        )  # Log watcher output path
        return _runtime.MEMORY_WATCHER_PROCESS  # Return watcher process object
    except Exception as exc:  # Preserve model execution on watcher startup failure
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to start memory watcher:"
            f" {exc}{_runtime.Style.RESET_ALL}"
        )  # Log watcher startup failure
        return None  # Return without watcher


def resolve_feature_source_spill_base_directory(
    file,
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Resolve the base directory used for temporary feature-source memmap files.

    :param file: Dataset file or directory identity for output-root resolution.
    :param config: Runtime configuration dictionary.
    :return: Existing base directory for temporary spill subdirectories.
    """

    if config is None:  # Use global configuration when no explicit configuration is supplied
        config = _runtime.CONFIG  # Assign global configuration
    memory_cfg = config.get("stacking", {}).get("memory_management", {})  # Read memory management settings
    configured_directory = memory_cfg.get("spill_directory", None)  # Read optional explicit spill directory
    if configured_directory:  # If operator configured a spill directory
        base_directory = _runtime.Path(str(configured_directory)).expanduser()  # Resolve configured directory path
    else:  # Use the dataset's stacking output area by default
        base_directory = (
            _runtime.Path(_runtime.get_stacking_output_dir(str(file), config)) / "Array_Cache"
        )  # Build dataset-local temporary array cache directory
    base_directory.mkdir(parents=True, exist_ok=True)  # Ensure base directory exists
    _runtime.cleanup_stale_feature_source_directories(
        base_directory, config=config
    )  # Remove only ownership-proven leftovers from terminated local processes
    return base_directory  # Return base directory path


def cleanup_stale_feature_source_directories(
    base_directory,
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Remove ownership-marked feature-source directories whose creating process is no longer active.

    :param base_directory: Array_Cache directory to inspect.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    host_identity = _runtime.hashlib.sha256(_runtime.platform.node().encode("utf-8")).hexdigest()[
        :12
    ]  # Identify only directories created on this host
    owned_name_pattern = _runtime.re.compile(
        r"^FeatureSource_([0-9a-f]{12})_([0-9]+)_([0-9]+)_[a-z0-9_]+$"
    )  # Match only the ownership-bearing directory format
    try:
        candidates = list(
            base_directory.iterdir()
        )  # Snapshot candidates so individual removals do not disturb iteration
    except Exception as exc:
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to inspect stale feature-source directories at"
            f" {base_directory}: {exc}{_runtime.Style.RESET_ALL}"
        )  # Log inspection failure without stopping evaluation
        return
    for candidate in candidates:  # Inspect only direct children of Array_Cache
        match = owned_name_pattern.fullmatch(candidate.name)  # Reject legacy and unrelated names conservatively
        if match is None or match.group(1) != host_identity or candidate.is_symlink() or not candidate.is_dir():
            continue  # Preserve directories without exact local ownership proof
        owner_pid = int(match.group(2))  # Read the creator PID from the directory name
        owner_create_time = int(match.group(3))  # Read the creator process birth time to detect PID reuse
        try:
            process_is_active = (
                int(_runtime.psutil.Process(owner_pid).create_time() * 1000000) == owner_create_time
            )  # Prove the exact owner process is still active
        except _runtime.psutil.NoSuchProcess:
            process_is_active = False  # A missing exact owner proves the directory is stale
        except (_runtime.psutil.AccessDenied, _runtime.psutil.ZombieProcess):
            process_is_active = True  # Preserve candidates when owner status cannot be proven safely
        if process_is_active:
            continue  # Never delete an active directory owned by this or another running process
        try:
            _runtime.shutil.rmtree(str(candidate))  # Delete only the exact ownership-proven stale directory
            _runtime.FEATURE_SOURCE_TEMP_DIRS.discard(
                str(candidate.resolve())
            )  # Remove any matching local tracking entry
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}[MEMORY] Removed stale feature-source spill directory:"
                f" {_runtime.BackgroundColors.CYAN}{candidate}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log stale cleanup when verbose
        except Exception as exc:
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to clean stale feature-source spill directory at"
                f" {candidate}: {exc}{_runtime.Style.RESET_ALL}"
            )  # Keep stale cleanup best-effort


def close_feature_source_memmap(
    array,
    array_name,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Flush and close one feature-source memmap explicitly.

    :param array: Array or memmap reference to release.
    :param array_name: Logical array name used in cleanup warnings.
    :return: None.
    """

    if not isinstance(array, _runtime.np.memmap):  # Regular in-memory arrays do not own file handles
        return
    try:
        array.flush()  # Flush pending bytes before closing the mapping
    except Exception as exc:
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to flush feature-source memmap {array_name}:"
            f" {exc}{_runtime.Style.RESET_ALL}"
        )  # Log without hiding the caller's error
    try:
        mmap_object = getattr(array, "_mmap", None)  # Resolve the NumPy-owned mmap handle
        if mmap_object is not None and not mmap_object.closed:  # Close only an open mapping
            mmap_object.close()  # Release the operating-system file mapping explicitly
    except Exception as exc:
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to close feature-source memmap {array_name}:"
            f" {exc}{_runtime.Style.RESET_ALL}"
        )  # Log without hiding the caller's error


def spill_array_to_memmap(
    array,
    temp_dir,
    name,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Copy one feature-source array into a temporary C-contiguous memmap.

    :param array: Source array to spill.
    :param temp_dir: Temporary directory that owns the memmap file.
    :param name: Logical array name used in the file name.
    :return: Tuple of memmap array and backing file path.
    """

    source = _runtime.np.asarray(array)  # Normalize source without changing dtype
    if source.ndim != 2:  # Feature-source arrays must be two-dimensional matrices
        raise ValueError(
            f"Feature source array {name} must be 2D, got shape {source.shape}"
        )  # Raise explicit shape error
    file_path = _runtime.os.path.join(
        temp_dir, f"{name}_{_runtime.uuid.uuid4().hex}.dat"
    )  # Build collision-resistant backing file path
    memmap_array = None  # Track a partial mapping for explicit failure cleanup
    try:
        memmap_array = _runtime.allocate_matrix(
            file_path, source.shape, source.dtype
        )  # Reserve physical space for disk-backed matrix
        memmap_array[:] = source  # Copy exact source values into the memmap without dtype conversion
        memmap_array.flush()  # Flush backing bytes before releasing the source array
        return memmap_array, file_path  # Return memmap and backing file path
    except Exception:
        _runtime.close_feature_source_memmap(
            memmap_array, name
        )  # Release a partially created mapping before removing its file
        if _runtime.os.path.exists(file_path):  # Remove only this failed spill file
            try:
                _runtime.os.unlink(file_path)  # Prevent a handled spill failure from leaving an orphan file
            except Exception as cleanup_exc:
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to remove partial feature-source memmap"
                    f" {file_path}: {cleanup_exc}{_runtime.Style.RESET_ALL}"
                )  # Do not hide the original spill error
        raise


def cleanup_feature_source_arrays(
    feature_source_arrays,
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Release feature evaluation arrays and remove any temporary spill files.

    :param feature_source_arrays: Mutable holder owning train and test evaluation matrices.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if not feature_source_arrays:  # Nothing to clean
        return  # Exit early
    spill_temp_dir = feature_source_arrays.get("spill_temp_dir")  # Resolve temporary spill directory if one was created
    try:
        _runtime.close_feature_source_memmap(
            feature_source_arrays.get("X_train_scaled"), "X_train_scaled"
        )  # Flush and close the train mapping before deletion
        _runtime.close_feature_source_memmap(
            feature_source_arrays.get("X_test_scaled"), "X_test_scaled"
        )  # Flush and close the test mapping before deletion
        feature_source_arrays["X_train_scaled"] = None  # Drop train source reference before deleting memmap files
        feature_source_arrays["X_test_scaled"] = None  # Drop test source reference before deleting memmap files
        _runtime.gc.collect()  # Reclaim ndarray or memmap objects before filesystem cleanup
        if spill_temp_dir and _runtime.os.path.isdir(
            spill_temp_dir
        ):  # Remove only this run's unique temporary directory
            _runtime.shutil.rmtree(spill_temp_dir)  # Delete temporary memmap files after handles are explicitly closed
        if spill_temp_dir and not _runtime.os.path.exists(spill_temp_dir):  # Stop tracking only after confirmed removal
            _runtime.FEATURE_SOURCE_TEMP_DIRS.discard(
                str(_runtime.Path(spill_temp_dir).resolve())
            )  # Remove this exact directory from the current-run tracker
    except Exception as exc:  # Keep cleanup best-effort
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to clean feature-source spill files at"
            f" {spill_temp_dir}: {exc}{_runtime.Style.RESET_ALL}"
        )  # Log cleanup failure
    finally:
        feature_source_arrays.clear()  # Clear holder so repeated cleanup is a no-op


def maybe_spill_feature_source_arrays(
    feature_source_arrays,
    file,
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Spill large feature evaluation matrices to disk-backed memmaps.

    :param feature_source_arrays: Mutable holder containing train and test evaluation matrices.
    :param file: Dataset file or directory identity for resolving spill location.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no explicit configuration is supplied
        config = _runtime.CONFIG  # Assign global configuration
    memory_cfg = config.get("stacking", {}).get("memory_management", {})  # Read memory management settings
    if not bool(memory_cfg.get("spill_full_feature_arrays_after_full_eval", True)):  # Honor operator disable switch
        return  # Leave arrays resident in memory
    if feature_source_arrays.get("spilled_to_memmap", False):  # Avoid duplicate spilling
        return  # Already spilled

    X_train_source = feature_source_arrays.get("X_train_scaled")  # Read current full train source matrix
    X_test_source = feature_source_arrays.get("X_test_scaled")  # Read current full test source matrix
    if X_train_source is None or X_test_source is None:  # Nothing usable to spill
        return  # Exit early
    total_nbytes = _runtime.get_array_nbytes(X_train_source) + _runtime.get_array_nbytes(
        X_test_source
    )  # Compute combined source matrix footprint
    min_nbytes = int(
        memory_cfg.get("spill_min_array_nbytes", 1073741824) or 0
    )  # Resolve threshold with zero as explicit always-spill
    if total_nbytes < min_nbytes:  # Skip small datasets where disk spill adds no value
        return  # Leave arrays in memory

    temp_dir = None  # Track temp dir for failure cleanup
    X_train_memmap = None  # Track train mapping for explicit failure cleanup
    X_test_memmap = None  # Track test mapping for explicit failure cleanup
    spill_completed = False  # Distinguish spill failures from non-critical completion-reporting failures
    try:
        base_directory = _runtime.resolve_feature_source_spill_base_directory(
            file, config=config
        )  # Resolve spill base directory
        host_identity = _runtime.hashlib.sha256(_runtime.platform.node().encode("utf-8")).hexdigest()[
            :12
        ]  # Identify the host that owns this temporary directory
        process_create_time = int(
            _runtime.psutil.Process(_runtime.os.getpid()).create_time() * 1000000
        )  # Pair PID with process birth time so reuse cannot mark a stale directory active
        temp_dir = str(
            _runtime.Path(
                _runtime.tempfile.mkdtemp(
                    prefix=f"FeatureSource_{host_identity}_{_runtime.os.getpid()}_{process_create_time}_",
                    dir=str(base_directory),
                )
            ).resolve()
        )  # Create an ownership-bearing unique spill directory
        _runtime.FEATURE_SOURCE_TEMP_DIRS.add(temp_dir)  # Track the directory immediately so partial spills are covered
        feature_source_arrays["spill_temp_dir"] = (
            temp_dir  # Expose the directory to every evaluation cleanup path before writing files
        )
        X_train_memmap, train_path = _runtime.spill_array_to_memmap(
            X_train_source, temp_dir, "X_train_scaled"
        )  # Spill train source matrix
        X_test_memmap, test_path = _runtime.spill_array_to_memmap(
            X_test_source, temp_dir, "X_test_scaled"
        )  # Spill test source matrix
        feature_source_arrays["X_train_scaled"] = (
            X_train_memmap  # Replace in-memory train matrix with memmap-backed matrix
        )
        feature_source_arrays["X_test_scaled"] = (
            X_test_memmap  # Replace in-memory test matrix with memmap-backed matrix
        )
        feature_source_arrays["spilled_to_memmap"] = True  # Mark holder as spilled
        feature_source_arrays["spill_paths"] = [train_path, test_path]  # Store backing paths for diagnostics
        spill_completed = True  # Preserve the usable mappings if later diagnostics fail
        del X_train_source, X_test_source  # Release old in-memory source references held by this helper
        _runtime.gc.collect()  # Reclaim old in-memory full matrices before the next feature subset is materialized

        event_metadata = {
            "dataset_source": file,
            "spill_temp_dir": temp_dir,
            "spilled_total_nbytes": total_nbytes,
            "spilled_total_nbytes_gb": round(total_nbytes / (1024**3), 4),
            "event_outcome": "completed",
        }  # Build compact spill event metadata
        if _runtime.memory_watcher_enabled(config):  # Add array layout details only when diagnostics are active
            event_metadata.update(
                _runtime.build_array_memory_metadata("feature_source_train", feature_source_arrays["X_train_scaled"])
            )  # Add train memmap metadata
            event_metadata.update(
                _runtime.build_array_memory_metadata("feature_source_test", feature_source_arrays["X_test_scaled"])
            )  # Add test memmap metadata
        _runtime.write_memory_phase_event(
            "after_feature_source_spill", config=config, **event_metadata
        )  # Publish spill completion event
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}[MEMORY] Spilled feature evaluation matrices"
            f" ({total_nbytes / (1024 ** 3):.2f} GiB) to temporary memmaps at"
            f" {_runtime.BackgroundColors.CYAN}{temp_dir}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log spill path when verbose
    except Exception as exc:  # Keep spill failure non-fatal so experiments preserve behavior
        if spill_completed:
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Feature-source memmap spill completed, but completion"
                f" reporting failed: {exc}{_runtime.Style.RESET_ALL}"
            )  # Preserve valid mappings after non-critical diagnostics fail
            return
        _runtime.close_feature_source_memmap(
            X_train_memmap, "X_train_scaled"
        )  # Release a completed train mapping after a later spill failure
        _runtime.close_feature_source_memmap(
            X_test_memmap, "X_test_scaled"
        )  # Release any completed test mapping after a later spill failure
        if temp_dir and _runtime.os.path.isdir(temp_dir):  # Clean failed partial spill directory
            try:
                _runtime.shutil.rmtree(temp_dir)  # Remove partial memmap files after explicitly closing mappings
            except Exception as cleanup_exc:
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to clean partial feature-source spill"
                    f" directory at {temp_dir}: {cleanup_exc}{_runtime.Style.RESET_ALL}"
                )  # Log cleanup failure without hiding the spill error
        if temp_dir and not _runtime.os.path.exists(temp_dir):  # Stop tracking only after confirmed removal
            _runtime.FEATURE_SOURCE_TEMP_DIRS.discard(
                str(_runtime.Path(temp_dir).resolve())
            )  # Remove the exact failed directory from current-run tracking
        feature_source_arrays.pop("spill_temp_dir", None)  # Restore the in-memory holder after failed spilling
        _runtime.write_memory_phase_event(
            "after_feature_source_spill",
            config=config,
            dataset_source=file,
            spilled_total_nbytes=total_nbytes,
            event_outcome=f"failed:{exc}",
        )  # Publish failed spill event when watcher is active
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Feature-source memmap spill failed; continuing with in-memory"
            f" arrays: {exc}{_runtime.Style.RESET_ALL}"
        )  # Warn operator that memory-saving spill is unavailable


def cleanup_tracked_feature_source_directories(
    config,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Retry removal of temporary feature-source directories created by this process.

    :param config: Runtime configuration dictionary.
    :return: None.
    """

    for temp_dir in list(_runtime.FEATURE_SOURCE_TEMP_DIRS):  # Snapshot current-run ownership entries for safe removal
        try:
            if _runtime.os.path.isdir(temp_dir):  # Remove only an exact directory created and tracked by this process
                _runtime.shutil.rmtree(temp_dir)  # Retry cleanup after evaluation-level handles have been released
            if not _runtime.os.path.exists(temp_dir):  # Confirm removal before clearing ownership tracking
                _runtime.FEATURE_SOURCE_TEMP_DIRS.discard(temp_dir)  # Mark this exact directory cleaned
        except Exception as exc:
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to clean tracked feature-source spill directory at"
                f" {temp_dir}: {exc}{_runtime.Style.RESET_ALL}"
            )  # Keep final cleanup best-effort


def build_memory_phase_metadata(
    config,
    metadata,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Build a compact phase-state record for the watcher.

    :param config: Runtime configuration dictionary.
    :param metadata: Phase-specific metadata values.
    :return: Phase-state metadata dictionary.
    """

    cfg = config if isinstance(config, dict) else _runtime.CONFIG  # Resolve runtime configuration
    watcher_cfg = _runtime.get_memory_watcher_config(cfg)  # Read watcher configuration
    event = {
        "run_id": watcher_cfg.get("run_id"),
        "main_pid": _runtime.os.getpid(),
        "execution_mode": cfg.get("execution", {}).get("execution_mode") if isinstance(cfg, dict) else None,
        "watcher_run_dir": watcher_cfg.get("run_directory"),
    }  # Build shared metadata base
    try:  # Add process/system memory snapshot only when watcher events are already being emitted
        process_info = _runtime.psutil.Process(
            _runtime.os.getpid()
        ).memory_info()  # Read current process memory counters
        virtual_memory = _runtime.psutil.virtual_memory()  # Read system RAM counters
        swap_memory = _runtime.psutil.swap_memory()  # Read system swap counters
        event["process_rss_gb"] = round(process_info.rss / (1024**3), 4)  # Store resident set size in GiB
        event["process_vms_gb"] = round(process_info.vms / (1024**3), 4)  # Store virtual memory size in GiB
        event["system_available_gb"] = round(
            virtual_memory.available / (1024**3), 4
        )  # Store currently available system RAM
        event["system_memory_percent"] = virtual_memory.percent  # Store system memory pressure percentage
        event["swap_used_gb"] = round(swap_memory.used / (1024**3), 4)  # Store current swap usage in GiB
        event["swap_percent"] = swap_memory.percent  # Store swap pressure percentage
    except Exception:  # Keep watcher metadata best-effort
        pass  # Do not let diagnostics interrupt model execution
    for key, value in metadata.items():  # Merge caller metadata
        event[key] = _runtime.sanitize_memory_watcher_value(value)  # Store normalized metadata value
    return event  # Return compact phase-state metadata


def write_memory_phase_event(
    phase,
    config,
    metadata,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Write the latest compact phase-state JSON atomically for the watcher process.

    :param phase: Phase name.
    :param config: Runtime configuration dictionary.
    :param metadata: Compact phase metadata.
    :return: None.
    """

    try:  # Keep diagnostics from interrupting model execution
        if not _runtime.memory_watcher_enabled(config):  # Skip phase writes when watcher is disabled
            return  # Leave without diagnostics
        state_path = _runtime.MEMORY_WATCHER_PHASE_STATE_PATH  # Read shared phase-state path
        if not state_path:  # Skip until watcher startup resolves the state path
            return  # Leave without diagnostics
        _runtime.MEMORY_WATCHER_EVENT_COUNTER += 1  # Increment monotonic event counter
        event_id = _runtime.MEMORY_WATCHER_EVENT_COUNTER  # Capture current event id
        event = _runtime.build_memory_phase_metadata(config, **metadata)  # Build compact metadata payload
        event["event_id"] = event_id  # Store phase event id
        event["timestamp"] = _runtime.datetime.datetime.now(
            _runtime.datetime.timezone.utc
        ).isoformat()  # Store phase timestamp
        event["phase"] = phase  # Store phase name
        tmp_path = f"{state_path}.{_runtime.os.getpid()}.{event_id}.tmp"  # Build same-directory temporary path
        with open(tmp_path, "w", encoding="utf-8") as file_obj:  # Write temporary phase state
            _runtime.json.dump(
                _runtime.sanitize_memory_watcher_value(event), file_obj, sort_keys=True
            )  # Serialize compact phase state
            file_obj.write("\n")  # Terminate JSON file
            file_obj.flush()  # Flush Python buffer
            _runtime.os.fsync(file_obj.fileno())  # Flush phase-state data to disk
        _runtime.os.replace(tmp_path, state_path)  # Atomically publish latest phase state
        phase_events_path = _runtime.os.path.join(
            _runtime.os.path.dirname(state_path), "phase_events.jsonl"
        )  # Resolve phase events JSONL path
        with open(
            phase_events_path, "a", encoding="utf-8"
        ) as events_file:  # Append an ordered main-process phase event
            events_file.write(
                _runtime.json.dumps(
                    {
                        "timestamp": event["timestamp"],
                        "event_type": "phase_event",
                        "phase_metadata": _runtime.sanitize_memory_watcher_value(event),
                    },
                    sort_keys=True,
                )
                + "\n"
            )  # Write compact phase event row
            events_file.flush()  # Flush phase event row promptly
        _runtime.write_memory_tracemalloc_report(phase, event_id, config=config)  # Write optional tracemalloc report
    except Exception as exc:  # Swallow watcher write failures
        try:  # Best-effort warning output
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Memory watcher phase write failed for phase {phase}:"
                f" {exc}{_runtime.Style.RESET_ALL}"
            )  # Log phase write failure
        except Exception:  # Ignore logging failure
            pass  # Continue training


def finalize_memory_watcher(
    config,
    phase,
    metadata,
    *,
    _runtime: MemoryLifecycleRuntime,
):
    """
    Publish terminal watcher phase metadata without waiting for the watcher sidecar.

    :param config: Runtime configuration dictionary.
    :param phase: Terminal phase name.
    :param metadata: Additional terminal metadata.
    :return: None.
    """

    try:  # Keep final diagnostics best-effort
        if not _runtime.memory_watcher_enabled(config):  # Skip when watcher is disabled
            return  # Leave without diagnostics
        if _runtime.MEMORY_WATCHER_FINALIZED:  # Avoid duplicate terminal phase writes
            return  # Leave without duplicate event
        _runtime.write_memory_phase_event(phase, config=config, **metadata)  # Publish terminal phase state
        _runtime.MEMORY_WATCHER_FINALIZED = True  # Mark terminal phase written
    except Exception:  # Never fail main cleanup due to watcher finalization
        pass  # Continue process shutdown
