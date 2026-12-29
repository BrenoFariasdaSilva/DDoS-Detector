"""Worker lifecycle implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from utils.stacking import run_eta
from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from typing import Optional

from typing import Any
import time

from utils.oom_restart import capture_unreaped_oom


def _capture_worker_oom(record: dict, baseline: dict | None) -> None:
    """Capture victim evidence before multiprocessing polls can reap the PID."""
    if 'oom_victim_evidence' in record:
        return
    pid = record['process'].pid
    evidence = capture_unreaped_oom(pid, baseline, record['started_monotonic'])
    if evidence is not None:
        record['oom_victim_evidence'] = evidence


def run_feature_set_process_worker(
    process_payload,
    status_queue,
    status_state,
    *,
    _runtime,
):
    """
    Run one persistent feature-set process queue.

    :param process_payload: Small worker payload containing paths, metadata, and task descriptors.
    :param status_queue: Multiprocessing queue carrying only small lifecycle records.
    :param status_state: Shared process-safe global and feature-local counters.
    :return: None.
    """

    from contextlib import ExitStack
    from utils.stacking.process_titles import process_title
    from utils.stacking.run_context import scope

    config = process_payload["config"]
    run_id = config.get("stacking", {}).get("experiment_run", 1)
    execution_id = config.get("runtime", {}).get("execution_id", "")
    with (
        process_title(
            process_payload.get("runtime_process_name"),
            "Feature",
            run_id,
            feature=process_payload.get("feature_set", ""),
            worker=process_payload.get("worker_index", 1),
        ),
        scope(run_id=run_id, phase="worker", role="Feature", execution_id=execution_id),
        ExitStack() as streams,
    ):
        if process_payload.get("relay_augmentation"):
            from utils.provenance import relay_augmentation

            streams.enter_context(relay_augmentation(status_queue.put))
        if "augmentation_proof" in process_payload:
            from utils.stacking.synthetic_cache import bind

            active = bind(
                process_payload["config"], process_payload["source_files"], process_payload["augmentation_file_paths"]
            )
            active.synthetic_scope["validated"] = process_payload["augmentation_proof"]
            process_payload["config"] = active
        _run_feature_queue(process_payload, status_queue, status_state, streams, _runtime)


def _run_feature_queue(process_payload, status_queue, status_state, streams, _runtime):
    """Keep one stable feature identity across every queued task, including error reporting."""
    from utils.stacking.run_context import task_scope
    from utils.stacking.run_sinks import contextual_streams

    resource_state: dict[str, Any] = {
        "original_resources": None,
        "ratio_data": None,
        "active_ratio": None,
        "cache_dict": {},
    }  # Track bounded worker resources and the latest cache snapshot
    active_task: Optional[dict] = None  # Track exact task identity for failure and abrupt-death reporting
    capacity_gate: Any = process_payload.get(
        "capacity_gate"
    )  # Resolve the coordinator-owned matrix-capacity admission gate
    augmented_capacity_gate: Any = process_payload.get(
        "augmented_capacity_gate"
    )  # Resolve the coordinator-owned augmented artifact admission gate
    acquired_capacity_gate: Any = None  # Track the exact phase gate owned for exception-safe release
    capacity_acquired = False  # Track admission ownership for exception-safe release
    retention_lock = None
    try:  # Surface every child failure through both status queue and nonzero exit code
        retention_lock = _runtime.acquire_model_retention_session_lock(exclusive=False)
        _runtime.configure_feature_process_parent_death(
            process_payload["coordinator_pid"]
        )  # Prevent spawned work from surviving a killed detached coordinator
        _runtime.initialize_feature_process_logger(
            process_payload["config"]
        )  # Initialize append-only process-safe child logging after spawn
        streams.enter_context(contextual_streams())
        task_queue = list(
            process_payload["tasks"]
        )  # Copy only matrix-free descriptors into feature-local sequential order
        process_payload["optimized_params"] = _runtime.models_for_feature(
            process_payload["optimized_params"], process_payload["feature_set"]
        )
        model_maps = (
            _runtime.build_feature_process_model_maps(process_payload["config"], process_payload["optimized_params"])
            if task_queue
            else {}
        )  # Rebuild estimator prototypes only when this cache-first queue contains pending work
        source_descriptor = (process_payload.get("shared_resources") or {}).get(
            "X_train_scaled"
        )  # Read shared source shape and dtype metadata without reopening data
        matrix_resource = (
            source_descriptor["path"] if source_descriptor else "artifact-backed"
        )  # Report exact backing identity without opening matrix data
        matrix_shape = (
            (source_descriptor["shape"][0], process_payload["feature_metadata"]["feature_count"])
            if source_descriptor
            else (process_payload["expected_train_count"], process_payload["feature_metadata"]["feature_count"])
        )  # Resolve startup matrix shape from small metadata
        matrix_dtype = (
            source_descriptor["dtype"] if source_descriptor else "artifact-backed"
        )  # Resolve startup dtype without loading combination data
        feature_start_status = _runtime.read_feature_process_status(status_state)["features"][
            process_payload["feature_set"]
        ]  # Read exact cache-first feature status before this worker processes its queue
        status_queue.put(
            {
                "status": "started",
                "feature_set": process_payload["feature_set"],
                "worker_index": process_payload["worker_index"],
                "pid": _runtime.os.getpid(),
                "ppid": _runtime.os.getppid(),
                "queue_size": len(task_queue),
                "cached_count": feature_start_status["cached"],
                "pending_count": len(task_queue),
                "matrix_resource": matrix_resource,
                "matrix_shape": matrix_shape,
                "matrix_dtype": matrix_dtype,
            }
        )  # Report only small startup metadata to the coordinator
        resource_state["cache_dict"] = _runtime.load_cache_results(
            process_payload["cache_ref_file"], config=process_payload["config"], notify_discovery=False
        )  # Initialize the worker-local cache snapshot
        phase_order = list(
            process_payload.get("phase_order") or dict.fromkeys(task.get("augmentation_ratio") for task in task_queue)
        )  # Use coordinator global phases or local task phases for focused callers.
        phase_barrier = process_payload.get(
            "phase_barrier"
        )  # Resolve cross-feature phase synchronization when coordinator provides it.
        for phase_ratio in phase_order:  # Complete original phase and each augmented ratio as isolated global waves.
            phase_tasks = [
                task for task in task_queue if task.get("augmentation_ratio") == phase_ratio
            ]  # Select only pending tasks belonging to current global phase.
            phase_capacity_gate = (
                augmented_capacity_gate
                if phase_ratio is not None and augmented_capacity_gate is not None
                else capacity_gate
            )  # Serialize augmented model loading while retaining matrix-derived original capacity
            for task in phase_tasks:  # Process current feature set's cache-miss tasks for this phase sequentially.
                if phase_capacity_gate is not None:  # Recheck capacity before every combination.
                    if isinstance(phase_capacity_gate, dict):
                        _runtime.acquire_dynamic_feature_capacity(
                            phase_capacity_gate,
                            process_payload["feature_set"],
                            process_payload["worker_index"],
                            phase_ratio,
                        )  # Recheck current RAM before each admission.
                    else:
                        print(
                            f"[RESOURCE CAPACITY] Feature Set={process_payload['feature_set']} | Worker"
                            f" Index={process_payload['worker_index']} | PID={_runtime.os.getpid()} | State=Waiting |"
                            f" Ratio={phase_ratio}"
                        )  # Log phase-specific capacity wait.
                        _runtime.sys.stdout.flush()  # Flush wait evidence before blocking.
                        phase_capacity_gate.acquire()  # Wait for coordinator-established phase admission.
                        print(
                            f"[RESOURCE CAPACITY] Feature Set={process_payload['feature_set']} | Worker"
                            f" Index={process_payload['worker_index']} | PID={_runtime.os.getpid()} | State=Admitted |"
                            f" Ratio={phase_ratio}"
                        )  # Log admitted phase.
                        _runtime.sys.stdout.flush()  # Flush admission evidence before allocation.
                    acquired_capacity_gate = phase_capacity_gate  # Preserve the exact acquired gate for failure cleanup
                    capacity_acquired = True  # Record current combination admission ownership.
                try:
                    active_task = task  # Record current task before lifecycle transition.
                    with task_scope(task, process_payload.get("attack_types_combined"), _runtime):
                        _runtime.process_feature_process_task(
                            task, process_payload, model_maps, resource_state, status_queue, status_state
                        )
                    active_task = None  # Clear successfully completed task identity.
                finally:
                    if capacity_acquired:  # Release current combination admission before next task.
                        if isinstance(acquired_capacity_gate, dict):
                            _runtime.release_dynamic_feature_capacity(
                                acquired_capacity_gate
                            )  # Wake waiters so they recheck current RAM.
                        else:
                            acquired_capacity_gate.release()  # Admit another configured worker into current phase.
                        acquired_capacity_gate = None  # Clear released phase gate ownership
                        capacity_acquired = False  # Clear combination admission ownership.
            _runtime.cleanup_feature_process_original_resources(
                resource_state["original_resources"]
            )  # Release original resources before augmentation or next phase.
            resource_state["original_resources"] = None  # Clear released original resource mapping.
            _runtime.cleanup_feature_process_ratio_data(
                resource_state["ratio_data"]
            )  # Release current ratio mappings after final local task using them.
            resource_state["ratio_data"] = None  # Clear released ratio mapping.
            resource_state["active_ratio"] = None  # Clear released ratio identity.
            _runtime.gc.collect()  # Reclaim all phase-owned Python objects before another worker is admitted
            if (
                phase_ratio is not None and _runtime.sys.platform == "linux"
            ):  # Return freed glibc heap pages before releasing augmented admission
                try:  # Keep allocator trimming best-effort across Linux C runtimes
                    malloc_trim = getattr(
                        _runtime.ctypes.CDLL(None), "malloc_trim", None
                    )  # Resolve glibc heap trimming when available
                    if malloc_trim is not None:  # Skip Linux runtimes without glibc malloc trimming
                        malloc_trim(0)  # Release free allocator pages to the operating system immediately
                except (AttributeError, OSError):  # Preserve evaluation when allocator symbols are unavailable
                    pass  # Continue with garbage-collected phase resources
            barrier_rank = (
                phase_barrier.wait() if phase_barrier is not None else 0
            )  # Wait until every feature worker releases current phase resources.
            if (
                barrier_rank == 0 and phase_ratio is not None and process_payload.get("augmentation_shared_directory")
            ):  # Let one synchronized worker remove current shared ratio files.
                for entry in _runtime.os.scandir(
                    process_payload["augmentation_shared_directory"]
                ):  # Enumerate only coordinator-owned ratio artifacts after all mappings close.
                    if entry.is_file():  # Preserve directory ownership while deleting current ratio files and locks.
                        _runtime.os.unlink(
                            entry.path
                        )  # Remove current ratio descriptor, memmaps, and build lock before next ratio.
            if phase_barrier is not None:  # Prevent next-ratio loading until synchronized shared cleanup completes.
                phase_barrier.wait()  # Release every worker into next global phase together.
        status_queue.put(
            {
                "status": "done",
                "feature_set": process_payload["feature_set"],
                "worker_index": process_payload["worker_index"],
                "pid": _runtime.os.getpid(),
            }
        )  # Report small successful terminal metadata
        print(
            f"[WORKER DONE] Feature Set={process_payload['feature_set']} | Worker"
            f" Index={process_payload['worker_index']} | PID={_runtime.os.getpid()} | Queue Size={len(task_queue)}"
        )  # Log successful persistent worker completion
        _runtime.sys.stdout.flush()  # Flush terminal worker evidence before interpreter exit
    except BaseException as error:  # Surface exceptions, interrupts, and memory failures to the coordinator
        error_traceback = _runtime.traceback.format_exc()  # Serialize only the small textual child traceback
        try:  # Keep status reporting best-effort before preserving child failure
            status_queue.put(
                {
                    "status": "error",
                    "feature_set": process_payload.get("feature_set"),
                    "worker_index": process_payload.get("worker_index"),
                    "pid": _runtime.os.getpid(),
                    "global_id": active_task.get("global_id") if active_task else None,
                    "error": str(error),
                    "exception_type": type(error).__name__,
                    "traceback": error_traceback,
                    **_runtime.build_feature_process_task_status_fields(active_task),
                }
            )  # Send complete child failure context without matrices
        except Exception as queue_error:  # Preserve the original child exception if status transport fails
            try:  # Keep Telegram setup from replacing the worker failure.
                _runtime.setup_telegram_bot(
                    config=process_payload.get("config")
                )  # Reuse existing Telegram setup only when the parent status channel is unavailable
                _runtime.report_stacking_execution_failure(
                    "Feature-set worker status transport failure",
                    error,
                    {
                        "failure": {
                            "feature_set": process_payload.get("feature_set"),
                            "worker_index": process_payload.get("worker_index"),
                            "pid": _runtime.os.getpid(),
                            "global_id": active_task.get("global_id") if active_task else None,
                            "error": str(error),
                            "exception_type": type(error).__name__,
                            "traceback": error_traceback,
                        },
                        "task": active_task,
                        "process_payload": process_payload,
                        "transport_exception": queue_error,
                    },
                )  # Send child-owned fallback because the coordinator may receive only an exit code
            except (
                Exception
            ) as telegram_error:  # Preserve the original worker exception during fallback notification failure.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Worker failure notification fallback failed:"
                    f" {telegram_error}{_runtime.Style.RESET_ALL}"
                )  # Log fallback failure without replacing the worker error
        raise  # Preserve a nonzero child exit code and original traceback
    finally:  # Release every process-owned resource after success, failure, or termination handling
        _runtime.cleanup_feature_process_original_resources(
            resource_state["original_resources"]
        )  # Close any remaining original memmaps and owned feature files
        _runtime.cleanup_feature_process_ratio_data(
            resource_state["ratio_data"]
        )  # Release any remaining current-ratio augmented resources
        if capacity_acquired:  # Release only a capacity slot owned by this worker
            if isinstance(acquired_capacity_gate, dict):
                _runtime.release_dynamic_feature_capacity(
                    acquired_capacity_gate
                )  # Wake waiters so they recheck current RAM.
            else:
                # Admit the next configured feature worker after complete matrix cleanup
                acquired_capacity_gate.release()
            acquired_capacity_gate = None  # Clear released phase gate ownership
            capacity_acquired = False  # Clear local ownership before logger shutdown
        try:
            streams.close()  # Complete any pending contextual lines while the logger still owns its file.
        finally:
            try:  # Flush and close only this child process's logger handle
                if _runtime.logger is not None:
                    _runtime.logger.flush()
                    _runtime.logger.close()
            except Exception:  # Keep logger cleanup from replacing a child failure
                pass
            finally:
                try:
                    _runtime.cleanup_tracked_feature_source_directories(config=process_payload.get("config"))
                finally:
                    if retention_lock is not None:
                        retention_lock.close()


def execute_feature_set_processes(
    pending_by_feature,
    process_payload,
    tasks,
    cached_results,
    process_context=None,
    process_target=None,
    *,
    _runtime,
):
    """
    Execute persistent feature-set child processes through an explicit spawn context.

    :param pending_by_feature: Matrix-free pending queues partitioned by feature set.
    :param process_payload: Small shared process payload.
    :param tasks: Complete authoritative dynamic task plan.
    :param cached_results: Valid pre-start cached results keyed by global ID.
    :param process_context: Optional multiprocessing context for deterministic focused validation.
    :param process_target: Optional worker target preserving the production target by default.
    :return: Final synchronized global and feature-local status snapshot.
    """

    context = (
        process_context
        if process_context is not None
        else _runtime.mp.get_context(_runtime.FEATURE_PROCESS_START_METHOD)
    )  # Select clean interpreter instead of inheriting BLAS, logger, pandas, or estimator state
    worker_target = (
        process_target if process_target is not None else _runtime.run_feature_set_process_worker
    )  # Use the production worker unless focused validation supplies an equivalent lifecycle target
    pending_count = sum(
        len(queue_tasks) for queue_tasks in pending_by_feature.values()
    )  # Derive pending count from actual cache-filtered queues
    if len(cached_results) + pending_count != len(
        tasks
    ):  # Reject lost or duplicate task classification before creating children
        raise RuntimeError(
            f"Feature-process partition mismatch: cached={len(cached_results)}, pending={pending_count},"
            f" total={len(tasks)}"
        )  # Surface authoritative plan mismatch
    status_state = _runtime.create_feature_process_status(
        context, tasks, pending_by_feature
    )  # Initialize all shared counters from dynamic plan and cache state
    pending_tasks = [
        task for queue_tasks in pending_by_feature.values() for task in queue_tasks
    ]  # Flatten actual cache-filtered pending work once.
    eta_pending_run_experiments_state = _runtime.create_eta_pending_run_experiments_state(
        context, pending_tasks
    )  # Build shared pending-run duration state without extra cache reads.
    tasks_by_global_id = {
        task["global_id"]: dict(task, attack_types_combined=process_payload.get("attack_types_combined"))
        for task in tasks
    }  # Index the authoritative dynamic plan for completion-event verification
    execution_id = _runtime.ensure_execution_id(
        process_payload["config"]
    )  # Resolve the one top-level execution identity for coordinator-owned registry updates
    from utils.stacking.coordinator_journal import CoordinatorJournal

    journal = CoordinatorJournal(_runtime, process_payload, tasks_by_global_id, execution_id)
    runtime_skip_state = _runtime.create_feature_process_runtime_skip_state(
        context, tasks
    )  # Create tiny shared skip flags before workers receive task lists
    _runtime.RUNTIME_COMBINATION_REGISTRY.register_tasks(
        execution_id, tasks
    )  # Register the authoritative plan before child processes can report lifecycle events
    for task in tasks:  # Mark cache-recovered tasks before accepting Telegram skip commands
        if task.get("global_id") in cached_results:
            _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                execution_id, task.get("global_id"), _runtime.REGISTRY_COMPLETED, last_event="cached"
            )  # Cache hits are not pending runtime work
    active_cancel_global_ids: set[Any] = set()  # Track accepted active cancellations until the worker reports skipped
    _runtime.drain_feature_process_runtime_skip_messages(
        execution_id, runtime_skip_state, active_cancel_global_ids
    )  # Apply already-received pending skip commands before worker startup
    notified_global_ids: set[Any] = set()  # Track one coordinator-owned result notification attempt per combination
    notified_training_start_global_ids: set[Any] = (
        set()
    )  # Track one coordinator-owned training-start notification attempt per non-cached combination
    notified_training_eta_global_ids: set[Any] = (
        set()
    )  # Track one coordinator-owned training-ETA notification attempt per non-cached combination
    training_start_unavailable_global_ids: set[Any] = set()  # Track start notifications that reported unavailable ETA
    notification_acknowledgements = {
        feature_set_name: context.Value("q", 0) for feature_set_name in process_payload["feature_mode_names"]
    }  # Create one monotonic acknowledgement per persistent feature worker
    new_best_decisions = {
        feature_set_name: context.Value("q", 0) for feature_set_name in process_payload["feature_mode_names"]
    }  # Create one signed authoritative best-result response per worker.
    from utils import provenance

    for task in tasks:  # Log each valid pre-start cache result without changing already initialized counters
        if task.get("global_id") not in cached_results:  # Skip pending tasks during cache recovery reporting
            continue  # Move to next authoritative task
        _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
            execution_id, task.get("global_id"), _runtime.REGISTRY_COMPLETED, last_event="cached"
        )  # Mark pre-start cache recovery without assigning worker PID
        prefix = _runtime.format_feature_process_progress(
            task, status_state, pid=_runtime.os.getpid()
        )  # Build dynamic cache-first status from shared counters
        cached_progress = run_eta.ExperimentProgress(
            _runtime,
            task,
            lambda: _runtime.resolve_eta_pending_run_experiments_label(eta_pending_run_experiments_state),
            time.monotonic(),
        ).snapshot("Cache persistence", "Recovered")
        timing = run_eta.fields(cached_progress)
        print(
            f"{prefix} Cache recovery completed | Feature Set={task['feature_set']} |"
            f" Classifier={task['classifier_name']} |"
            f" Hyperparameters={'Optimized' if task['hyperparameters_enabled'] else 'Default'} | Augmentation"
            f" Ratio={task['augmentation_ratio']} |"
            f" Testing={'Original' if task['augmentation_ratio'] is None else 'Augmented'}{timing}"
        )  # Report valid cached combination without data loading
        _runtime.send_feature_process_result_notification(
            dict(task, progress=cached_progress),
            _runtime.build_feature_process_notification_result(cached_results[task["global_id"]]),
            "cached",
            len(tasks),
            notified_global_ids,
        )  # Preserve established sequential cache notification semantics without a Finished message
        journal.record(task.get("global_id"), "cache_recovered")
        if provenance.enabled():
            provenance.record_cache_hit()
    initial_snapshot = _runtime.read_feature_process_status(
        status_state
    )  # Read exact startup state before any child transition
    print(
        f"[PLAN] Global={initial_snapshot['global']} | Features={initial_snapshot['features']}"
    )  # Log complete dynamic cached, pending, and feature-local totals
    capacity_decision = _runtime.resolve_feature_process_worker_capacity(
        pending_by_feature, process_payload
    )  # Resolve matrix admission after cache classification and shared-resource creation
    admitted_worker_count = capacity_decision[
        "admitted_worker_count"
    ]  # Read the deterministic simultaneous heavy-worker limit
    pending_worker_count = capacity_decision[
        "pending_worker_count"
    ]  # Read the number of configured workers with pending work
    capacity_gate = (
        _runtime.create_dynamic_feature_capacity_control(context, capacity_decision)
        if 0 < admitted_worker_count < pending_worker_count
        else None
    )  # Create one spawn-safe dynamic gate only when resource capacity reduces active concurrency
    augmented_capacity_gate = (
        context.BoundedSemaphore(capacity_decision["augmented_admitted_worker_count"])
        if 0
        < capacity_decision["augmented_admitted_worker_count"]
        < capacity_decision["pending_augmented_worker_count"]
        else None
    )  # Serialize augmented artifact loading only when multiple feature workers require it
    capacity_action = (
        "Gated" if capacity_gate is not None else "Unchanged"
    )  # Distinguish an enforced scheduling decision from full admission
    print(
        f"[RESOURCE CAPACITY] Decision={capacity_action} | Pending Workers={pending_worker_count} | Simultaneous"
        f" Workers={admitted_worker_count} | Augmented Workers={capacity_decision['pending_augmented_worker_count']} |"
        f" Simultaneous Augmented Workers={capacity_decision['augmented_admitted_worker_count']} | Available"
        f" Bytes={capacity_decision['available_bytes']} | Reserved Bytes={capacity_decision['reserve_bytes']} | Safe"
        f" Available Bytes={capacity_decision['safe_available_bytes']} | Largest Estimated Worker"
        f" Bytes={capacity_decision['largest_worker_bytes']} | Estimated"
        f" Bytes={capacity_decision['estimated_bytes_by_feature']}"
    )  # Log exact capacity evidence instead of silently reducing concurrency
    phase_order = list(
        dict.fromkeys(task.get("augmentation_ratio") for task in tasks)
    )  # Derive original and ratio waves from authoritative canonical plan.
    phase_barrier = (
        context.Barrier(len(process_payload["feature_mode_names"])) if process_payload["feature_mode_names"] else None
    )  # Synchronize configured feature workers at every phase boundary.
    status_queue = context.Queue()  # Create one small lifecycle channel for every persistent worker
    process_records: list[dict[str, Any]] = []  # Track every child for deterministic termination, joining, and closing
    failure = None  # Preserve the first surfaced child failure and traceback
    terminal_features: set[Any] = set()  # Track workers that reported successful or failed terminal status
    dead_poll_counts: dict[Any, Any] = {}  # Detect children that exit without a terminal status record
    running_task_by_feature: dict[Any, Any] = {}  # Track current task identities for abrupt worker-death reporting
    try:  # Ensure every started child is joined or terminated under all coordinator outcomes
        for feature_set_name in process_payload[
            "feature_mode_names"
        ]:  # Start exactly one persistent child per active feature set
            child_payload = dict(process_payload)  # Copy only the small shared metadata mapping
            child_payload["feature_set"] = feature_set_name  # Assign this child its sole feature-set identity
            child_payload["worker_key"] = _runtime.resolve_feature_set_worker_key(
                feature_set_name
            )  # Assign the concise configured feature-set process identity
            child_payload["worker_index"] = 1  # Use the only safely supported worker index
            if provenance.enabled():
                child_payload["relay_augmentation"] = True
            child_payload["tasks"] = list(
                pending_by_feature[feature_set_name]
            )  # Assign only matrix-free feature-local pending descriptors
            child_payload["feature_metadata"] = process_payload["feature_metadata_by_name"][
                feature_set_name
            ]  # Assign only this feature set's small names and indices
            child_payload["notification_acknowledgement"] = notification_acknowledgements[
                feature_set_name
            ]  # Pass one small feature-local synchronization value without Telegram credentials or result data
            child_payload["new_best_decision"] = new_best_decisions[
                feature_set_name
            ]  # Return coordinator comparison without transporting exact evaluation vectors.
            child_payload["runtime_skip_state"] = runtime_skip_state  # Pass only spawn-safe skip flags to workers
            child_payload["eta_pending_run_experiments_state"] = (
                eta_pending_run_experiments_state  # Pass shared pending-run duration state to workers.
            )
            child_payload["capacity_gate"] = (
                capacity_gate  # Share only the coordinator-owned admission semaphore with every configured worker
            )
            child_payload["augmented_capacity_gate"] = (
                augmented_capacity_gate  # Share one admission slot for persisted-model augmented evaluation
            )
            child_payload["phase_order"] = phase_order  # Give every worker identical canonical global phase order.
            child_payload["phase_barrier"] = (
                # Prevent any worker from entering next ratio before all current-ratio work and cleanup finish.
                phase_barrier
            )
            child_payload["coordinator_pid"] = (
                _runtime.os.getpid()
            )  # Give the spawned worker exact parent identity for orphan prevention
            _runtime.validate_feature_process_payload(
                child_payload
            )  # Prove no matrices, labels, DataFrames, or estimators will be pickled into the child
            worker_key = _runtime.resolve_feature_set_worker_key(
                feature_set_name
            )  # Resolve configured role identity once
            process = context.Process(
                target=worker_target,
                args=(child_payload, status_queue, status_state),
                name=f"Stacking-{worker_key.upper()}-1",
            )  # Build one long-lived OS process for complete feature queue
            for existing in process_records:
                _capture_worker_oom(existing, process_payload.get('oom_kill_baseline'))
            process.start()  # Start the persistent child after complete cache classification
            process_records.append(
                {
                    "feature_set": feature_set_name,
                    "worker_key": worker_key,
                    "process": process,
                    'started_monotonic': time.monotonic(),
                }
            )  # Retain exact child ownership metadata
        print(
            f"[CONCURRENCY] Started {len(process_records)} feature workers with start"
            f" method={_runtime.FEATURE_PROCESS_START_METHOD} and"
            f" workers={process_payload['config']['evaluation']['feature_set_workers']}"
        )  # Log feature-worker count without claiming total OS child count
        _runtime.log_feature_process_tree(
            process_records
        )  # Distinguish feature workers from watcher, resource tracker, and other auxiliary children
        while (
            len(terminal_features) < len(process_records) and failure is None
        ):  # Monitor until every worker completes or one failure surfaces
            _runtime.drain_feature_process_runtime_skip_messages(
                execution_id, runtime_skip_state, active_cancel_global_ids
            )  # Apply configured-chat skip commands without blocking status monitoring
            try:  # Receive one small child lifecycle record with bounded coordinator polling
                status = status_queue.get(timeout=0.25)  # Poll without blocking deterministic child-death detection
            except _runtime.queue_module.Empty:  # Inspect child exit codes when no lifecycle record arrives
                for record in process_records:  # Inspect every nonterminal worker process
                    feature_set_name = record["feature_set"]  # Resolve the tracked feature identity
                    process = record["process"]  # Resolve the tracked child process
                    _capture_worker_oom(record, process_payload.get('oom_kill_baseline'))
                    if (
                        feature_set_name in terminal_features or process.exitcode is None
                    ):  # Ignore reported or still-running children
                        continue  # Move to the next process record
                    dead_poll_counts[feature_set_name] = (
                        dead_poll_counts.get(feature_set_name, 0) + 1
                    )  # Allow queue feeder delivery briefly after process exit
                    if (
                        dead_poll_counts[feature_set_name] >= 4
                    ):  # Surface an unreported child exit after one second of bounded polling
                        running_task = running_task_by_feature.get(
                            feature_set_name, {}
                        )  # Recover last reported current task when available
                        shared_global_id = int(
                            status_state["running_global_ids"][feature_set_name].value
                        )  # Recover active identity even when queue feeder transport was interrupted
                        failure = {
                            "feature_set": feature_set_name,
                            "global_id": running_task.get("global_id") or shared_global_id or None,
                            "error": f"Child exited without terminal status, exitcode={process.exitcode}",
                            "traceback": "",
                        }  # Preserve deterministic child-death evidence
                        _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                            execution_id,
                            failure.get("global_id"),
                            _runtime.REGISTRY_FAILED,
                            worker_pid=process.pid,
                            last_event="child_exit",
                            error=failure["error"],
                        )  # Mark the recovered active task failed in the coordinator registry
                        journal.record(failure.get("global_id"), "child_exit", process.pid)
                        break  # Stop inspecting after the first failure
                continue  # Resume status monitoring or leave after failure assignment
            except Exception as transport_error:  # Surface lifecycle queue failures as coordinator-owned run failures
                _exit_if_coordinator_memory_exhaustion()
                failure = {
                    "feature_set": None,
                    "global_id": None,
                    "error": f"Feature-set status queue failed: {transport_error}",
                    "exception_type": type(transport_error).__name__,
                    "traceback": _runtime.traceback.format_exc(),
                }  # Preserve queue failure evidence for Telegram and logs
                continue  # Leave the monitor loop through the common failure path
            status_type = status.get("status")  # Resolve the child lifecycle record type
            feature_set_name = status.get("feature_set")  # Resolve the child feature identity
            if status_type == "augmentation_evidence":
                provenance.accept_augmentation(status["event"])
                continue
            if status_type == "error":  # Preserve the first complete child exception and traceback
                if status.get("global_id") is None:  # Recover task identity when exception transport lacked it
                    status["global_id"] = running_task_by_feature.get(feature_set_name, {}).get(
                        "global_id"
                    )  # Use last explicit running event from this worker
                _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                    execution_id,
                    status.get("global_id"),
                    _runtime.REGISTRY_FAILED,
                    worker_pid=status.get("pid"),
                    last_event="error",
                    error=status.get("error"),
                )  # Mark exact child failure without interpreting it operationally
                journal.record_status(status)
                failure = status  # Store the surfaced child failure for deterministic sibling termination
                terminal_features.add(feature_set_name)  # Mark the reporting worker terminal
            elif status_type == "done":  # Record one successful worker terminal state
                terminal_features.add(feature_set_name)  # Mark the feature queue complete
                running_task_by_feature.pop(feature_set_name, None)  # Clear terminal worker current-task identity
            elif (
                status_type == "started"
            ):  # Accept process startup metadata without emitting normal combination output.
                continue  # Preserve startup status consumption while keeping normal logs active-only.
            elif status_type == "running":  # Track exact current combination for abrupt-death status reconciliation
                journal.record_status(status)
                running_task_by_feature[feature_set_name] = status  # Store only small task identity metadata
                _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                    execution_id,
                    status.get("global_id"),
                    _runtime.REGISTRY_STARTING,
                    worker_pid=status.get("pid"),
                    last_event="running",
                )  # Associate this worker PID with only its current task
            elif (
                status_type == "training_start"
            ):  # Send one coordinator-owned start notification before worker fitting begins
                _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                    execution_id,
                    status.get("global_id"),
                    _runtime.REGISTRY_ACTIVE,
                    worker_pid=status.get("pid"),
                    last_event="training_start",
                )  # Mark expensive classifier work active at the real start event
                journal.record_status(status)
                _runtime.send_feature_process_training_start_notification(
                    status,
                    tasks_by_global_id,
                    len(tasks),
                    notified_training_start_global_ids,
                    training_start_unavailable_global_ids,
                    notification_acknowledgements,
                )  # Deliver or isolate the start event and release the worker
            elif (
                status_type == "training_eta"
            ):  # Send one coordinator-owned ETA notification after real progress reports ETA
                _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                    execution_id,
                    status.get("global_id"),
                    _runtime.REGISTRY_ACTIVE,
                    worker_pid=status.get("pid"),
                    last_event="training_eta",
                    eta=status.get("eta"),
                )  # Keep active state and latest ETA metadata only
                _runtime.send_feature_process_training_eta_notification(
                    status,
                    tasks_by_global_id,
                    len(tasks),
                    notified_training_eta_global_ids,
                    training_start_unavailable_global_ids,
                )  # Deliver or isolate the ETA event without releasing worker state
            elif (
                status_type == "progress"
            ):  # Surface one cache or computation completion from shared authoritative state
                running_task_by_feature.pop(feature_set_name, None)  # Clear completed current-task identity
                registry_state = (
                    _runtime.REGISTRY_SKIPPED if status.get("event") == "skipped" else _runtime.REGISTRY_COMPLETED
                )  # Keep skipped work terminal but unsuccessful
                _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                    execution_id,
                    status.get("global_id"),
                    registry_state,
                    worker_pid=status.get("pid"),
                    last_event=status.get("event"),
                )  # Remove worker PID ownership before the worker can take another task
                journal.record_status(status)
                progress_snapshot = _runtime.read_feature_process_status(
                    status_state
                )  # Read consistent cross-process counters after transition
                feature_snapshot = progress_snapshot["features"][
                    feature_set_name
                ]  # Resolve feature-local status for concise coordinator logging
                print(
                    f"[COORDINATOR STATUS] Feature Set={feature_set_name} | Global ID={status.get('global_id')} |"
                    f" Event={status.get('event')} | Global={progress_snapshot['global']} | Feature={feature_snapshot}"
                )  # Log dynamic global and feature-local runtime state
                if status.get("event") != "skipped":  # Skipped work has no persisted result to notify or acknowledge
                    _runtime.handle_feature_process_result_notification(
                        status,
                        tasks_by_global_id,
                        len(tasks),
                        notified_global_ids,
                        notification_acknowledgements,
                        new_best_decisions,
                    )  # Send and return authoritative new-best decision after durable persistence.
                elif status.get("global_id") in active_cancel_global_ids:
                    _runtime.send_telegram_message(
                        _runtime.TELEGRAM_BOT,
                        _runtime.format_skip_ack(
                            "Successfully aborted", execution_id, status.get("global_id"), detail="Execution continuing"
                        ),
                    )
                active_cancel_global_ids.discard(
                    status.get("global_id")
                )  # Clear stale accepted-cancel markers when natural completion wins the race
        if failure is not None:  # Stop sibling work after preserving already persisted results from the failed grid
            empty_notification_polls = 0  # Bound coordinator shutdown draining after the first surfaced worker failure
            while (
                empty_notification_polls < 2
            ):  # Allow already-published persisted-result events to reach the coordinator before termination
                try:  # Poll briefly for completion events already in multiprocessing feeder transport
                    pending_status = status_queue.get(
                        timeout=0.1
                    )  # Receive one queued lifecycle event without waiting on active training
                except _runtime.queue_module.Empty:  # Count consecutive empty polls before deterministic shutdown
                    empty_notification_polls += 1  # Stop after two empty transport windows
                    continue  # Poll once more or continue to sibling termination
                empty_notification_polls = 0  # Continue draining while queued events remain available
                journal.record_status(pending_status)
                if (
                    pending_status.get("status") == "training_start"
                ):  # Handle any already-queued start event before terminating siblings
                    _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                        execution_id,
                        pending_status.get("global_id"),
                        _runtime.REGISTRY_ACTIVE,
                        worker_pid=pending_status.get("pid"),
                        last_event="training_start",
                    )  # Preserve active registry state for already-queued start records
                    _runtime.send_feature_process_training_start_notification(
                        pending_status,
                        tasks_by_global_id,
                        len(tasks),
                        notified_training_start_global_ids,
                        training_start_unavailable_global_ids,
                        notification_acknowledgements,
                    )  # Release a worker waiting on start notification handling
                    continue  # Continue draining remaining queued events
                if (
                    pending_status.get("status") == "training_eta"
                ):  # Handle any already-queued ETA event before terminating siblings
                    _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                        execution_id,
                        pending_status.get("global_id"),
                        _runtime.REGISTRY_ACTIVE,
                        worker_pid=pending_status.get("pid"),
                        last_event="training_eta",
                        eta=pending_status.get("eta"),
                    )  # Preserve active ETA metadata for already-queued records
                    _runtime.send_feature_process_training_eta_notification(
                        pending_status,
                        tasks_by_global_id,
                        len(tasks),
                        notified_training_eta_global_ids,
                        training_start_unavailable_global_ids,
                    )  # Send or suppress one queued ETA notification
                    continue  # Continue draining remaining queued events
                if (
                    pending_status.get("status") == "progress"
                ):  # Preserve terminal registry state for already-queued completion records
                    running_task_by_feature.pop(
                        pending_status.get("feature_set"), None
                    )  # Clear completed current-task identity from the coordinator mirror
                    registry_state = (
                        _runtime.REGISTRY_SKIPPED
                        if pending_status.get("event") == "skipped"
                        else _runtime.REGISTRY_COMPLETED
                    )  # Keep skipped work terminal but unsuccessful
                    _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                        execution_id,
                        pending_status.get("global_id"),
                        registry_state,
                        worker_pid=pending_status.get("pid"),
                        last_event=pending_status.get("event"),
                    )  # Remove worker PID ownership before sibling termination
                if (
                    pending_status.get("event") != "skipped"
                ):  # Skipped work has no persisted result to notify or acknowledge
                    _runtime.handle_feature_process_result_notification(
                        pending_status,
                        tasks_by_global_id,
                        len(tasks),
                        notified_global_ids,
                        notification_acknowledgements,
                        new_best_decisions,
                    )  # Send or acknowledge persisted result and return authoritative new-best decision.
            for record in process_records:  # Terminate only children that remain active
                running_task = running_task_by_feature.get(
                    record["feature_set"], {}
                )  # Resolve any current task owned by this worker before termination
                if (
                    running_task.get("global_id") is not None
                ):  # Mark interrupted sibling ownership before signaling the process
                    _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                        execution_id,
                        running_task.get("global_id"),
                        _runtime.REGISTRY_FAILED,
                        worker_pid=running_task.get("pid") or record["process"].pid,
                        last_event="terminated_after_failure",
                        error="Terminated after sibling failure",
                    )  # Clear PID ownership for later safe control logic
                process = record["process"]  # Resolve one tracked child
                _capture_worker_oom(record, process_payload.get('oom_kill_baseline'))
                if process.is_alive():  # Avoid signaling a child that already exited
                    process.terminate()  # Request deterministic sibling termination
                    journal.record(running_task.get("global_id"), "termination_requested", process.pid)
        for record in process_records:  # Join every child after success or termination request
            process = record["process"]  # Resolve one tracked child
            _capture_worker_oom(record, process_payload.get('oom_kill_baseline'))
            process.join(
                30.0 if failure is not None else None
            )  # Wait without a production timeout on healthy long-running classifiers
            if process.is_alive():  # Escalate only a child that ignored termination after a surfaced failure
                process.kill()  # Force termination so no orphan survives coordinator failure
                process.join(10.0)  # Reap the force-terminated child deterministically
            if failure is None and process.exitcode != 0:  # Surface any nonzero exit missed by the status channel
                running_task = running_task_by_feature.get(
                    record["feature_set"], {}
                )  # Recover last reported active task when available
                failure = {
                    "feature_set": record["feature_set"],
                    "global_id": running_task.get("global_id"),
                    "error": f"Child exited with code {process.exitcode}",
                    "traceback": "",
                }  # Preserve exact exit evidence
                _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                    execution_id,
                    failure.get("global_id"),
                    _runtime.REGISTRY_FAILED,
                    worker_pid=process.pid,
                    last_event="child_exit",
                    error=failure["error"],
                )  # Mark missed nonzero child exit in the coordinator registry
                journal.record(failure.get("global_id"), "child_exit", process.pid)
        if failure is not None:  # Raise the complete child failure after every process has been reaped
            failure_snapshot = _runtime.reconcile_feature_process_status_after_failure(
                status_state, failure.get("feature_set")
            )  # Reconcile interrupted sibling tasks without claiming completion
            print(
                f"[COORDINATOR FAILURE STATUS] Global={failure_snapshot['global']} |"
                f" Features={failure_snapshot['features']}"
            )  # Persist accurate terminal failure counters
            for record in process_records:  # Enrich failure metadata from authoritative process handles
                if failure.get("feature_set") is not None and record["feature_set"] != failure.get(
                    "feature_set"
                ):  # Skip nonfailing feature workers
                    continue  # Move to the next process record
                process = record["process"]  # Resolve process handle for exit metadata
                failure.setdefault("child_pid", process.pid)  # Preserve child PID when the status payload omitted it
                failure['oom_victim_evidence'] = record.get('oom_victim_evidence', {'confirmed': False})
                failure.setdefault("exitcode", process.exitcode)  # Preserve exact multiprocessing exit code
                failure.setdefault(
                    "signal_name", _runtime.describe_process_exit_signal(process.exitcode)
                )  # Preserve signal name for negative exits
                break  # Stop after the matching feature or first coordinator-owned process
            failure_task = tasks_by_global_id.get(
                failure.get("global_id")
            )  # Resolve authoritative task metadata when available
            if (
                failure_task is None and failure.get("global_id") is not None
            ):  # Fall back to scalar lifecycle metadata when task lookup is unavailable.
                failure_task = {
                    "feature_set": failure.get("feature_set"),
                    "classifier_name": failure.get("classifier_name"),
                    "hyperparameters_enabled": failure.get("hyperparameters_enabled"),
                    "augmentation_ratio": failure.get("augmentation_ratio"),
                    "experiment_run": failure.get("experiment_run"),
                    "global_id": failure.get("global_id"),
                    "feature_local_position": failure.get("feature_local_position"),
                    "feature_local_total": failure.get("feature_local_total"),
                    "canonical_total": failure.get("canonical_total"),
                    "total_combinations": failure.get("total_combinations"),
                }  # Preserve fields propagated by the child status event.
            for detail_line in _runtime.format_failure_combination_details(
                failure_task
            ):  # Emit complete failing-combination fields to application logs.
                print(f"[COORDINATOR FAILURE COMBINATION] {detail_line}")  # Log one normalized failure detail.
            failure_error = RuntimeError(
                f"Feature-set worker failed for {failure.get('feature_set')} at Global ID {failure.get('global_id')}:"
                f" {failure.get('exception_type', 'Exception')}: {failure.get('error')}"
            )  # Build one concise surfaced child exception; traceback remains in structured failure context.
            setattr(failure_error, "status_snapshot", failure_snapshot)
            failure_context = {
                "failure": failure,
                "task": failure_task,
                "process_payload": process_payload,
                "status_snapshot": failure_snapshot,
            }  # Build one factual failure context for logging and Telegram.
            failure_context["resource_diagnostics"] = _runtime.capture_stacking_resource_diagnostics(
                failure_context
            )  # Capture parent-side memory, swap, process, and cgroup facts available after child death.
            print(
                f"[RESOURCE FAILURE SNAPSHOT] {failure_context['resource_diagnostics']}"
            )  # Persist failure-time resource facts in the ordinary stacking log.
            _runtime.schedule_oom_restart_if_needed(
                failure, failure_task, process_payload, failure_context
            )  # Attach exact OOM restart decision before Telegram reporting.
            _runtime.report_stacking_execution_failure(
                failure.get("category") or "Persistent feature-set worker failure", failure_error, failure_context
            )  # Notify before raising to outer pipeline layers
            raise failure_error  # Surface child exception, task identity, traceback, and accurate status
        final_snapshot = _runtime.read_feature_process_status(
            status_state
        )  # Read synchronized terminal status after every child exit
        final_global = final_snapshot["global"]  # Resolve global completion invariants
        if (
            final_global["completed"] + final_global["skipped"] != final_global["total"]
            or final_global["pending"] != 0
            or final_global["running"] != 0
            or final_global["failed"] != 0
        ):  # Reject lost, duplicated, failed, or unpersisted combinations
            terminal_error = RuntimeError(
                f"Persistent feature-set grid terminal status is incomplete: {final_global}"
            )  # Build exact dynamic process accounting error
            _runtime.report_stacking_execution_failure(
                "Persistent feature-set grid terminal status failure",
                terminal_error,
                {"process_payload": process_payload, "status_snapshot": final_snapshot},
            )  # Notify before raising incomplete coordinator status
            raise terminal_error  # Surface exact dynamic process accounting
        return final_snapshot  # Return verified global and feature-local terminal status
    finally:  # Reap and close every process and queue resource under all outcomes
        for (
            record
        ) in process_records:  # Inspect every process that may still be active after an unexpected coordinator error
            process = record["process"]  # Resolve the tracked child
            if process.is_alive():  # Terminate only an unreaped active process
                process.terminate()  # Prevent orphaned persistent workers
                process.join(10.0)  # Reap the terminated child
            if process.is_alive():  # Escalate a child that ignored graceful termination
                process.kill()  # Force child termination
                process.join(10.0)  # Reap the killed process
            try:  # Release the local multiprocessing Process handle after reaping
                process.close()  # Close coordinator-owned process resources
            except Exception:  # Keep handle cleanup from hiding the primary failure
                _exit_if_coordinator_memory_exhaustion()
                pass  # Preserve the coordinator outcome
        try:  # Close the coordinator-owned status queue and feeder thread
            status_queue.close()  # Stop accepting new lifecycle messages
            status_queue.join_thread()  # Join the coordinator queue feeder deterministically
        except Exception:  # Keep queue cleanup from hiding the primary failure
            _exit_if_coordinator_memory_exhaustion()
            pass  # Preserve the coordinator outcome


def run_persistent_feature_set_grid(
    _owned_original_df,
    file,
    source_files,
    attack_types_combined,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    hp_runs,
    augmentation_file_paths,
    augmentation_ratios,
    evaluation_plan,
    execution_mode_str,
    data_source_label,
    config,
    extra_trees_selected_features=None,
    plan_global_ids=None,
    canonical_total=None,
    skip_summary=None,
    *,
    _runtime,
):
    """
    Coordinate one complete cache-first persistent feature-set grid.

    :param original_df: Cleaned original dataset DataFrame.
    :param file: Dataset file or directory identity.
    :param source_files: Ordered original source files used for provenance.
    :param attack_types_combined: Combined attack scope, or None.
    :param feature_names: Ordered numeric input feature names.
    :param ga_selected_features: Ordered GA-selected feature names.
    :param pca_n_components: Selected PCA component count.
    :param rfe_selected_features: Ordered RFE-selected feature names.
    :param extra_trees_selected_features: Ordered Extra Trees-selected feature names.
    :param hp_runs: Ordered default and optimized estimator mappings.
    :param augmentation_file_paths: Located augmented source paths.
    :param augmentation_ratios: Ordered configured testing ratios.
    :param evaluation_plan: Complete authoritative ordered runtime plan.
    :param execution_mode_str: Separate-files or combined-files mode.
    :param data_source_label: Baseline data-source label used by the plan header.
    :param config: Runtime configuration dictionary.
    :param plan_global_ids: Optional mapping from eligible plan tuple to original canonical global ID.
    :param canonical_total: Optional original canonical plan total before skip filtering.
    :param skip_summary: Optional skip-rule summary for this eligible plan.
    :return: Tuple of globally ordered results and comparison rows.
    """

    original_df = _owned_original_df.pop()

    shared_resources = None  # Track coordinator-owned original memmaps for post-join deletion
    augmentation_shared_directory = None  # Track coordinator-owned lazy ratio memmaps for post-join deletion
    feature_mode_names = list(
        dict.fromkeys(item[0] for item in evaluation_plan)
    )  # Preserve authoritative feature-set ordering
    if not _runtime.persistent_feature_set_processes_enabled(
        feature_mode_names, config=config
    ):  # Reject accidental invocation while process execution is disabled
        raise ValueError(
            "Persistent feature-set grid invoked while evaluation.feature_set_workers is disabled"
        )  # Preserve explicit sequential fallback ownership
    if (
        config.get("stacking", {}).get("methods", {}).get("stacking", True)
    ):  # Limit this production process path to individual classifier queues
        raise ValueError(
            "Persistent feature-set processes require stacking.methods.stacking=false"
        )  # Reject unsupported stacking-classifier scheduling explicitly
    feature_metadata_by_name = _runtime.build_feature_process_metadata(
        feature_names, ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features
    )  # Build small ordered feature descriptors without matrices
    original_sample_count = int(
        len(original_df)
    )  # Record exact cleaned original population before releasing the DataFrame
    target_column = str(original_df.columns[-1])  # Preserve the established positional target identity
    label_classes = _runtime.normalize_metadata_for_json(
        _runtime.np.unique(original_df.iloc[:, -1].to_numpy(copy=False)).tolist()
    )  # Preserve exact LabelEncoder class order as small metadata
    tasks = _runtime.build_feature_process_plan(
        evaluation_plan,
        feature_metadata_by_name,
        original_sample_count,
        file,
        execution_mode_str,
        _runtime.get_current_experiment_run(config),
        plan_global_ids,
        canonical_total,
    )  # Build dynamic task identities without opening augmentation rows
    from utils.stacking.synthetic_cache import bind

    config = bind(config, source_files, augmentation_file_paths)
    cache_dict = _runtime.load_cache_results(
        file, config=config
    )  # Recover primary or backup cache before worker startup
    _runtime.annotate_previous_run_durations(
        tasks, file, config, attack_types_combined, cache_dict
    )  # Resolve historical duration labels once before progress notifications.
    _runtime.initialize_new_best_result_state(
        file, cache_dict, config=config
    )  # Seed dataset-best state before pending worker results can emit notifications.
    optimized_params = {}  # Accumulate coordinator-validated optimized parameter metadata
    coordinator_model_maps = {}  # Retain small coordinator prototypes only for preflight artifact validation
    for (
        hyperparameters_enabled,
        models_map,
        params_map,
    ) in hp_runs:  # Preserve runnable mode mappings from the authoritative plan source
        coordinator_model_maps[bool(hyperparameters_enabled)] = (
            models_map  # Store coordinator-only prototypes by HP mode
        )
        if hyperparameters_enabled:  # Capture only the optimized parameter mapping for worker-local reconstruction
            optimized_params.update(params_map)  # Preserve exact applied optimized parameters by classifier
    process_payload = {
        "file": file,
        "source_files": [str(path) for path in source_files],
        "attack_types_combined": attack_types_combined,
        "input_feature_names": [str(name) for name in feature_names],
        "target_column": target_column,
        "label_classes": label_classes,
        "execution_mode": execution_mode_str,
        "cache_ref_file": file,
        "config": config,
        "optimized_params": optimized_params,
        "augmentation_file_paths": [str(path) for path in augmentation_file_paths],
        "original_sample_count": original_sample_count,
        "expected_train_count": int(original_sample_count - _runtime.math.ceil(original_sample_count * 0.2)),
        "feature_mode_names": feature_mode_names,
        "feature_metadata_by_name": feature_metadata_by_name,
        "runtime_process_name": _runtime.CURRENT_RUNTIME_PROCESS_NAME,
    }  # Build one matrix-free shared worker payload
    process_payload["launch_command"] = _runtime.capture_execution_context(
        str(_runtime.Path(_runtime.__file__).resolve())
    )  # Capture exact launch command before workers start.
    process_payload["oom_kill_baseline"] = (
        _runtime.capture_oom_baseline()
    )  # Capture fresh cgroup OOM baseline before workers start.
    cached_results, pending_by_feature = _runtime.partition_feature_process_tasks(
        tasks, cache_dict, process_payload, coordinator_model_maps
    )  # Mark every combination cached or pending before any child starts
    runtime_skip_summary = skip_summary or {
        "canonical_total": int(canonical_total if canonical_total is not None else len(evaluation_plan)),
        "skipped": max(0, int(canonical_total if canonical_total is not None else len(evaluation_plan)) - len(tasks)),
        "eligible": len(tasks),
        "global_ids": plan_global_ids or {},
        "rule_match_counts": [],
        "skipped_combinations": [],
        "source": "Default",
        "rules": (),
    }  # Preserve explicit skip metadata for persistent reporting.
    print(
        _runtime.format_skip_summary_line(
            runtime_skip_summary,
            len(cached_results),
            sum(len(queue_tasks) for queue_tasks in pending_by_feature.values()),
        )
    )  # Log cache-aware skip and plan totals.
    _runtime.print_dataset_evaluation_header(
        data_source_label,
        evaluation_plan,
        execution_mode_str,
        attack_types_combined,
        cached_results=cached_results,
        pending_by_feature=pending_by_feature,
        skip_summary=runtime_skip_summary,
    )  # Print cache-classified recovered and pending plan blocks before worker startup
    pending_original_exists = any(
        task["augmentation_ratio"] is None for queue_tasks in pending_by_feature.values() for task in queue_tasks
    )  # Determine whether any child requires original fitting data
    pending_augmented_exists = any(
        task["augmentation_ratio"] is not None for queue_tasks in pending_by_feature.values() for task in queue_tasks
    )  # Determine whether any child requires lazy shared augmentation data
    pca_cache_context = {
        "execution_mode": execution_mode_str,
        "data_source": "Original",
        "experiment_mode": "original_only",
        "augmentation_ratio": None,
        "target_column": target_column,
        "original_sample_count": original_sample_count,
        "augmented_sample_count": 0,
        "test_size": 0.2,
        "random_state": config.get("evaluation", {}).get("random_state", 42),
        "experiment_run": _runtime.get_current_experiment_run(config),
        "stratified": True,
        "augmentation_merged_into_training_after_split": False,
        "attack_types": _runtime.normalize_metadata_for_json(attack_types_combined),
    }  # Preserve the run-specific PCA split and source identity
    try:  # Keep shared resources alive until every child has exited
        if (
            pending_original_exists or pending_augmented_exists
        ):  # Augmented evaluations may require retraining missing or incompatible original-trained models.
            shared_resources = _runtime.create_feature_process_shared_resources(
                original_df, file, config
            )  # Keep exact coordinator-owned original training split available to every reconstruction worker.
        if (
            pending_augmented_exists
        ):  # Allocate shared ratio backing only when at least one uncached augmented task requires it
            from utils.stacking.synthetic_lineage import check_sources

            process_payload["validated_sources"] = check_sources(
                augmentation_file_paths, source_files, lambda frame=original_df: frame, feature_names, config
            )
            process_payload["augmentation_proof"] = config.synthetic_scope["validated"]
            augmentation_shared_directory = _runtime.create_feature_process_temp_directory(
                file, config=config
            )  # Create one coordinator-owned directory for lazily published ratio pairs
        process_payload["shared_resources"] = (
            shared_resources  # Pass only paths, shapes, dtypes, and preprocessing path to children
        )
        process_payload["original_split_identity"] = (
            shared_resources.get("original_split_identity") if isinstance(shared_resources, dict) else None
        )  # Pass exact row-proven split identity to artifact validation.
        process_payload["preprocessing_time_s"] = (
            shared_resources.get("preprocessing_time_s") if isinstance(shared_resources, dict) else None
        )  # Pass measured preprocessing seconds to worker result rows.
        process_payload["augmentation_shared_directory"] = (
            augmentation_shared_directory  # Pass only the coordinator-owned lazy ratio directory path to children
        )
        process_payload["pca_cache_context"] = pca_cache_context  # Pass only small PCA provenance metadata
        del original_df  # Release the coordinator's complete original DataFrame before spawned workers begin
        _runtime.gc.collect()  # Reclaim coordinator dataset memory after safe shared-resource creation
        _runtime.execute_feature_set_processes(
            pending_by_feature, process_payload, tasks, cached_results
        )  # Start one configured worker per active feature set with plan-derived status
        return _runtime.collect_feature_process_results(
            tasks, process_payload
        )  # Reload all completed results in original global order
    except Exception as e:
        _runtime.report_stacking_execution_failure(
            "Persistent feature-set grid failure",
            e,
            {"process_payload": process_payload, "dataset": file, "execution_mode": execution_mode_str},
        )  # Notify before re-raising a persistent-grid failure
        raise
    finally:  # Delete coordinator-owned memmaps only after execute_feature_set_processes has joined every child
        active_exception = (
            _runtime.sys.exc_info()[0] is not None
        )  # Detect whether cleanup is running during an existing failure
        if shared_resources is not None:  # Remove only a shared directory created by this coordinator
            try:  # Keep cleanup failure reporting from hiding an active classifier failure
                _runtime.cleanup_feature_process_directory(
                    shared_resources.get("temp_dir")
                )  # Delete shared backing after no child can retain a mapping
            except Exception as cleanup_error:  # Report cleanup aborts through Telegram when they affect the run
                _runtime.report_stacking_execution_failure(
                    "Persistent feature-set shared-resource cleanup failure",
                    cleanup_error,
                    {"process_payload": process_payload, "dataset": file, "execution_mode": execution_mode_str},
                )  # Notify cleanup failure with available dataset context
                if not active_exception:  # Raise cleanup failure only when no primary exception is active
                    raise  # Preserve cleanup failure as the abort reason
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Shared-resource cleanup failed during active failure:"
                    f" {cleanup_error}{_runtime.Style.RESET_ALL}"
                )  # Log secondary cleanup failure without replacing the original
        if augmentation_shared_directory is not None:  # Remove only lazy ratio backing created by this coordinator
            try:  # Keep cleanup failure reporting from hiding an active classifier failure
                _runtime.cleanup_feature_process_directory(
                    augmentation_shared_directory
                )  # Delete every ratio pair only after all feature processes have exited
            except Exception as cleanup_error:  # Report cleanup aborts through Telegram when they affect the run
                _runtime.report_stacking_execution_failure(
                    "Persistent feature-set augmentation cleanup failure",
                    cleanup_error,
                    {"process_payload": process_payload, "dataset": file, "execution_mode": execution_mode_str},
                )  # Notify cleanup failure with available dataset context
                if not active_exception:  # Raise cleanup failure only when no primary exception is active
                    raise  # Preserve cleanup failure as the abort reason
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Augmentation cleanup failed during active failure:"
                    f" {cleanup_error}{_runtime.Style.RESET_ALL}"
                )  # Log secondary cleanup failure without replacing the original


def create_feature_process_shared_resources(
    original_df,
    file,
    config,
    *,
    _runtime,
):
    """
    Create coordinator-owned shared original-data resources.

    :param original_df: Cleaned original dataset DataFrame.
    :param file: Dataset file or directory identity.
    :param config: Runtime configuration dictionary.
    :return: Small shared-resource descriptor mapping.
    """

    preprocessing_started_at = (
        _runtime.time.perf_counter()
    )  # Start preprocessing timer for split, encoding, and scaling.
    data_splits = _runtime.prepare_evaluation_data_splits(
        original_df, config=config, include_lstm_metadata=True, lstm_source_file=file
    )  # Reuse the unchanged scaling, split, labels, seeds, and LSTM row provenance
    preprocessing_time_s = (
        _runtime.time.perf_counter() - preprocessing_started_at
    )  # Stop preprocessing timer before feature-process matrix persistence.
    if data_splits is None:  # Reject an unusable single-class dataset before child startup
        raise ValueError(
            "Persistent feature-set evaluation requires at least two target classes"
        )  # Surface the unchanged classification requirement
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder, train_row_metadata, test_row_metadata = (
        data_splits  # Unpack the unchanged original-only preprocessing outputs
    )
    temp_dir = _runtime.create_feature_process_temp_directory(
        file, config=config
    )  # Create one coordinator-owned shared backing directory
    try:  # Remove partial shared resources if any persistence step fails
        source_names = _runtime.pd.Index(
            _runtime.pd.concat([train_row_metadata["source_file"], test_row_metadata["source_file"]], ignore_index=True)
            .astype(str)
            .unique()
        )  # Encode every split source before memmap storage.
        source_lookup = {
            name: index for index, name in enumerate(source_names.tolist())
        }  # Build stable source IDs for both partitions.
        train_source_codes = _runtime.np.asarray(
            [source_lookup[value] for value in train_row_metadata["source_file"].astype(str)], dtype=_runtime.np.int64
        )  # Encode train source IDs without storing objects.
        test_source_codes = _runtime.np.asarray(
            [source_lookup[value] for value in test_row_metadata["source_file"].astype(str)], dtype=_runtime.np.int64
        )  # Encode test source IDs without storing objects.
        split_hasher = _runtime.hashlib.sha256()  # Build exact original partition identity from row provenance.
        for split_values in (
            train_source_codes,
            train_row_metadata["row_order"].to_numpy(dtype=_runtime.np.int64),
            test_source_codes,
            test_row_metadata["row_order"].to_numpy(dtype=_runtime.np.int64),
        ):  # Include every original train and held-out test row identity.
            split_hasher.update(
                _runtime.np.ascontiguousarray(split_values).view(_runtime.np.uint8)
            )  # Hash row identities without serializing full feature matrices.
        original_split_identity = split_hasher.hexdigest()  # Preserve deterministic proof of fixed original partitions.
        descriptors = {
            "X_train_scaled": _runtime.persist_feature_process_array(X_train_scaled, temp_dir, "X_train_scaled"),
            "X_test_scaled": _runtime.persist_feature_process_array(X_test_scaled, temp_dir, "X_test_scaled"),
            "y_train": _runtime.persist_feature_process_array(y_train, temp_dir, "y_train"),
            "y_test": _runtime.persist_feature_process_array(y_test, temp_dir, "y_test"),
            "train_source_file": _runtime.persist_feature_process_array(
                _runtime.np.asarray(train_source_codes, dtype=_runtime.np.int64), temp_dir, "train_source_file"
            ),
            "test_source_file": _runtime.persist_feature_process_array(test_source_codes, temp_dir, "test_source_file"),
            "train_row_order": _runtime.persist_feature_process_array(
                _runtime.pd.to_numeric(train_row_metadata["row_order"], errors="raise").to_numpy(
                    dtype=_runtime.np.int64
                ),
                temp_dir,
                "train_row_order",
            ),
            "test_row_order": _runtime.persist_feature_process_array(
                _runtime.pd.to_numeric(test_row_metadata["row_order"], errors="raise").to_numpy(
                    dtype=_runtime.np.int64
                ),
                temp_dir,
                "test_row_order",
            ),
        }  # Persist exact matrices, labels, and LSTM provenance as read-only reopenable files
        descriptors["original_split_identity"] = (
            original_split_identity  # Persist fixed original partition identity without storing rows in payload.
        )
        preprocessing_path = _runtime.os.path.join(
            temp_dir, "preprocessing.joblib"
        )  # Resolve the small fitted preprocessing bundle path
        _runtime.write_stacking_pca_artifact_atomically(
            {"scaler": scaler, "label_encoder": label_encoder}, preprocessing_path, "joblib"
        )  # Persist fitted preprocessing without any full matrices
        descriptors["preprocessing_path"] = (
            preprocessing_path  # Add only the small bundle path to the cross-process payload
        )
        descriptors["preprocessing_time_s"] = (
            preprocessing_time_s  # Store measured preprocessing seconds for worker result rows.
        )
        descriptors["temp_dir"] = temp_dir  # Record coordinator ownership for post-join cleanup
    except Exception:  # Remove only the partial coordinator-owned resources before propagating
        _runtime.cleanup_feature_process_directory(temp_dir)  # Delete incomplete shared backing files
        raise  # Preserve the original shared-resource failure
    finally:  # Release coordinator in-memory split outputs after safe disk persistence
        del (
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test,
            scaler,
            label_encoder,
            train_row_metadata,
            test_row_metadata,
            data_splits,
        )  # Drop every large or fitted coordinator reference
        _runtime.gc.collect()  # Reclaim original split memory before child startup
    return descriptors  # Return only small paths, shapes, dtypes, and fitted preprocessing path


def prepare_feature_process_original_resources(
    process_payload,
    *,
    _runtime,
):
    """
    Prepare original-data resources for one persistent feature-set worker.

    :param process_payload: Small feature-set worker payload.
    :return: Worker-owned arrays, preprocessing objects, transformer, and cleanup metadata.
    """

    shared_resources = process_payload.get("shared_resources")  # Read coordinator-owned memmap descriptors
    if not shared_resources:  # Reject original fitting without coordinator-shared resources
        raise RuntimeError(
            "Original feature-process tasks require coordinator-owned shared memmaps"
        )  # Surface missing shared-resource metadata
    X_train_source = _runtime.open_feature_process_array(
        shared_resources["X_train_scaled"]
    )  # Reopen the shared training matrix read-only
    X_test_source = _runtime.open_feature_process_array(
        shared_resources["X_test_scaled"]
    )  # Reopen the shared testing matrix read-only
    y_train = _runtime.open_feature_process_array(
        shared_resources["y_train"]
    )  # Reopen shared training labels read-only
    y_test = _runtime.open_feature_process_array(shared_resources["y_test"])  # Reopen shared testing labels read-only
    train_row_metadata = _runtime.pd.DataFrame(
        {
            "source_file": _runtime.np.asarray(
                _runtime.open_feature_process_array(shared_resources["train_source_file"]), dtype=_runtime.np.int64
            ),
            "row_order": _runtime.np.asarray(
                _runtime.open_feature_process_array(shared_resources["train_row_order"]), dtype=_runtime.np.int64
            ),
        }
    )  # Rebuild train provenance for LSTM windows.
    test_row_metadata = _runtime.pd.DataFrame(
        {
            "source_file": _runtime.np.asarray(
                _runtime.open_feature_process_array(shared_resources["test_source_file"]), dtype=_runtime.np.int64
            ),
            "row_order": _runtime.np.asarray(
                _runtime.open_feature_process_array(shared_resources["test_row_order"]), dtype=_runtime.np.int64
            ),
        }
    )  # Rebuild test provenance for LSTM windows.
    preprocessing_bundle = _runtime.load(
        shared_resources["preprocessing_path"]
    )  # Load only the small fitted scaler and label encoder bundle
    scaler = preprocessing_bundle["scaler"]  # Resolve the unchanged fitted StandardScaler
    label_encoder = preprocessing_bundle["label_encoder"]  # Resolve the unchanged fitted LabelEncoder
    feature_metadata = process_payload["feature_metadata"]  # Resolve this worker's small feature descriptor
    chunk_rows = int(
        process_payload["config"]
        .get("stacking", {})
        .get("memory_management", {})
        .get("process_memmap_chunk_rows", 100000)
    )  # Resolve bounded selected-column materialization
    transformer = None  # Initialize the optional fitted PCA transformer
    temp_dir = None  # Full Features reuses coordinator-owned source mappings without worker-owned backing files
    try:  # Remove worker-owned feature files if materialization fails
        if (
            process_payload["feature_set"] == "Full Features"
        ):  # Reuse the exact coordinator-owned scaled matrices without copying every column
            X_train_feature = X_train_source  # Preserve exact full-feature values, order, dtype, and backing resource
            X_test_feature = X_test_source  # Preserve exact full-feature values, order, dtype, and backing resource
        elif (
            process_payload["feature_set"] == "PCA Components"
        ):  # Reuse the exact existing PCA fitting and transformation path
            temp_dir = _runtime.create_feature_process_temp_directory(
                process_payload["file"], config=process_payload["config"]
            )  # Create PCA worker-owned feature backing
            X_train_materialized, X_test_materialized, transformer = _runtime.apply_pca_transformation(
                X_train_source,
                X_test_source,
                feature_metadata["feature_count"],
                file_path=process_payload["file"],
                config=process_payload["config"],
                feature_names=process_payload["input_feature_names"],
                scaler=scaler,
                source_files=process_payload["source_files"],
                cache_context=process_payload["pca_cache_context"],
            )  # Preserve PCA component count, fitting data, cache, and thread control
            train_descriptor = _runtime.persist_feature_process_array(
                X_train_materialized, temp_dir, "X_train_feature", chunk_rows=chunk_rows
            )  # Spill exact PCA training output to worker-owned disk backing
            test_descriptor = _runtime.persist_feature_process_array(
                X_test_materialized, temp_dir, "X_test_feature", chunk_rows=chunk_rows
            )  # Spill exact PCA testing output to worker-owned disk backing
            del X_train_materialized, X_test_materialized  # Release dense PCA outputs immediately after safe spill
            _runtime.gc.collect()  # Reclaim transient PCA output memory before classifier fitting
            X_train_feature = _runtime.open_feature_process_array(
                train_descriptor
            )  # Reopen PCA training output read-only
            X_test_feature = _runtime.open_feature_process_array(test_descriptor)  # Reopen PCA testing output read-only
        else:  # Materialize the configured selected columns directly to worker-owned memmaps
            temp_dir = _runtime.create_feature_process_temp_directory(
                process_payload["file"], config=process_payload["config"]
            )  # Create selected-feature worker-owned backing
            X_train_feature = _runtime.materialize_feature_process_subset(
                X_train_source, feature_metadata["indices"], temp_dir, "X_train_feature", chunk_rows
            )  # Materialize exact ordered training columns in bounded slices
            X_test_feature = _runtime.materialize_feature_process_subset(
                X_test_source, feature_metadata["indices"], temp_dir, "X_test_feature", chunk_rows
            )  # Materialize exact ordered testing columns in bounded slices
    except Exception:  # Release opened shared mappings and worker-owned files before propagating
        _runtime.cleanup_feature_process_directory(temp_dir)  # Remove partial worker-owned feature backing
        for array_name, array in (
            ("X_train_source", X_train_source),
            ("X_test_source", X_test_source),
            ("y_train", y_train),
            ("y_test", y_test),
        ):  # Close every opened coordinator-owned mapping
            _runtime.close_feature_source_memmap(array, array_name)  # Release this worker's read-only mapping only
        raise  # Preserve the original materialization failure
    source_cleanup_required = (
        process_payload["feature_set"] != "Full Features"
    )  # Avoid storing duplicate references when full matrices are the shared source mappings
    return {
        "X_train": X_train_feature,
        "X_test": X_test_feature,
        "y_train": y_train,
        "y_test": y_test,
        "train_row_metadata": train_row_metadata,
        "test_row_metadata": test_row_metadata,
        "X_train_source": X_train_source if source_cleanup_required else None,
        "X_test_source": X_test_source if source_cleanup_required else None,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "transformer": transformer,
        "temp_dir": temp_dir,
    }  # Return bounded worker evaluation resources and exact cleanup ownership


def cleanup_feature_process_original_resources(
    resources,
    *,
    _runtime,
):
    """
    Release original-data resources owned or opened by one worker.

    :param resources: Worker original-data resource mapping, or None.
    :return: None.
    """

    if not resources:  # Treat absent resources as an idempotent cleanup
        return  # Exit without filesystem operations
    arrays = [
        resources.get("X_train"),
        resources.get("X_test"),
        resources.get("y_train"),
        resources.get("y_test"),
        resources.get("X_train_source"),
        resources.get("X_test_source"),
    ]  # Collect every mapping opened by this worker
    temp_dir = resources.get("temp_dir")  # Resolve only this worker's owned backing directory
    resources.clear()  # Drop fitted preprocessing and transformer references before mapping cleanup
    _runtime.cleanup_feature_process_directory(
        temp_dir, arrays=arrays
    )  # Close mappings and delete only worker-owned feature files


def load_shared_feature_process_ratio_data(
    process_payload,
    ratio,
    *,
    _runtime,
):
    """
    Lazily create or reopen one coordinator-owned augmentation ratio resource.

    :param process_payload: Small feature-set worker payload.
    :param ratio: Augmentation ratio required by the next combination.
    :return: Ratio-specific read-only feature and encoded-label memmaps.
    """

    shared_directory = str(
        process_payload["augmentation_shared_directory"]
    )  # Resolve the coordinator-owned shared augmentation directory
    ratio_identity = _runtime.hashlib.sha256("complete_synthetic_population".encode("utf-8")).hexdigest()[
        :16
    ]  # Share one ratio-independent synthetic candidate population across every ratio.
    descriptor_path = _runtime.os.path.join(
        shared_directory, f"ratio_{ratio_identity}.json"
    )  # Resolve the atomically published ratio descriptor
    build_lock_path = _runtime.os.path.join(
        shared_directory, ".augmentation_build.lock"
    )  # Serialize complete augmented-source reconstruction across every ratio
    build_lock = _runtime.acquire_stacking_artifact_lock(
        build_lock_path, exclusive=True
    )  # Prevent complete augmented-source duplication across feature processes
    frame_data = None  # Track a builder's transient full-source sample views for exception-safe release
    X_shared = None  # Track a reopened shared feature memmap during descriptor validation
    y_shared = None  # Track a reopened shared encoded-label memmap during descriptor validation
    source_shared = None  # Track compact source identities for augmented sequence building.
    order_shared = None  # Track source-local row chronology for augmented sequence building.
    try:  # Publish or reopen one complete ratio pair while holding the process-safe build lock
        descriptor = None  # Initialize the shared descriptor as unavailable
        if _runtime.os.path.isfile(descriptor_path):  # Reuse a ratio already published by another feature process
            try:  # Parse and validate the small descriptor before opening its backing files
                with open(
                    descriptor_path, "r", encoding="utf-8"
                ) as descriptor_file:  # Open the atomically published descriptor
                    descriptor = _runtime.json.load(
                        descriptor_file
                    )  # Parse paths, shapes, dtypes, ratio, and ordered schema
                if (
                    descriptor.get("population") != "complete"
                    or descriptor.get("input_feature_names") != process_payload["input_feature_names"]
                ):  # Require the complete synthetic population and ordered input schema identity
                    descriptor = None  # Rebuild an incompatible descriptor inside this isolated run directory
                if descriptor is not None:  # Reopen only a semantically compatible descriptor
                    X_shared = _runtime.open_feature_process_array(
                        descriptor["X_raw"]
                    )  # Reopen sampled raw features read-only
                    y_shared = _runtime.open_feature_process_array(
                        descriptor["y_encoded"]
                    )  # Reopen sampled encoded labels read-only
                    source_shared = _runtime.open_feature_process_array(
                        descriptor["source_codes"]
                    )  # Require persisted row provenance for every ratio.
                    order_shared = _runtime.open_feature_process_array(
                        descriptor["row_orders"]
                    )  # Require persisted source-local chronology.
                    if (
                        X_shared.shape[0] != y_shared.shape[0]
                        or X_shared.shape[0] != source_shared.shape[0]
                        or X_shared.shape[0] != order_shared.shape[0]
                        or X_shared.shape[1] != len(process_payload["input_feature_names"])
                    ):  # Require complete matching row and feature dimensions
                        raise ValueError(
                            "Shared augmentation ratio dimensions are incompatible"
                        )  # Reject incomplete or stale backing bytes
            except Exception:  # Rebuild after an interrupted or incompatible descriptor publication
                _runtime.close_feature_source_memmap(
                    X_shared, "augmentation_X_raw"
                )  # Close any partially validated shared feature mapping
                _runtime.close_feature_source_memmap(
                    y_shared, "augmentation_y_encoded"
                )  # Close any partially validated shared label mapping
                _runtime.close_feature_source_memmap(
                    source_shared, "augmentation_source_codes"
                )  # Release rejected source IDs.
                _runtime.close_feature_source_memmap(
                    order_shared, "augmentation_row_orders"
                )  # Release rejected row chronology.
                X_shared = None  # Clear the rejected feature mapping
                y_shared = None  # Clear the rejected label mapping
                source_shared = None  # Clear rejected provenance mappings.
                order_shared = None  # Clear rejected provenance mappings.
                descriptor = None  # Mark the ratio resource for deterministic rebuilding
                try:  # Remove only the invalid small descriptor while preserving coordinator ownership
                    _runtime.os.unlink(descriptor_path)  # Prevent another worker from reopening rejected metadata
                except FileNotFoundError:  # Accept a descriptor already absent after interrupted publication
                    pass  # Continue rebuilding under the held process lock
        if descriptor is None:  # Materialize this ratio once when no complete shared pair exists
            frame_data = _runtime.load_feature_process_ratio_frame_data(
                process_payload, ratio
            )  # Reuse exact augmentation combination, preprocessing, sampling, and row ordering
            y_encoded = _runtime.np.asarray(
                frame_data["y_encoded"], dtype=_runtime.np.int64
            )  # Reuse labels encoded with the coordinator-proven original-training classes.
            X_descriptor = _runtime.persist_feature_process_array(
                frame_data["X_raw"], shared_directory, f"ratio_{ratio_identity}_X_raw"
            )  # Persist the exact sampled raw features without dtype conversion
            y_descriptor = _runtime.persist_feature_process_array(
                y_encoded, shared_directory, f"ratio_{ratio_identity}_y_encoded"
            )  # Persist exact encoded labels as portable integer bytes
            source_descriptor = _runtime.persist_feature_process_array(
                frame_data["source_codes"], shared_directory, f"ratio_{ratio_identity}_source_codes"
            )  # Persist per-row file IDs.
            order_descriptor = _runtime.persist_feature_process_array(
                frame_data["row_orders"], shared_directory, f"ratio_{ratio_identity}_row_orders"
            )  # Persist per-row original chronology.
            descriptor = {
                "population": "complete",
                "input_feature_names": list(process_payload["input_feature_names"]),
                "X_raw": X_descriptor,
                "y_encoded": y_descriptor,
                "source_codes": source_descriptor,
                "row_orders": order_descriptor,
            }  # Publish the complete synthetic population and provenance descriptor
            descriptor["dashboard_source_observation"] = frame_data.get("dashboard_source_observation")
            descriptor["synthetic_source_snapshot"] = frame_data.get("synthetic_source_snapshot")
            _runtime.write_stacking_pca_artifact_atomically(
                descriptor, descriptor_path, "json"
            )  # Publish metadata only after both complete backing files are durable
            X_shared = _runtime.open_feature_process_array(
                X_descriptor
            )  # Reopen the published sampled feature matrix read-only
            y_shared = _runtime.open_feature_process_array(
                y_descriptor
            )  # Reopen the published encoded labels read-only
            source_shared = _runtime.open_feature_process_array(
                source_descriptor
            )  # Reopen source codes without full source frames.
            order_shared = _runtime.open_feature_process_array(order_descriptor)  # Reopen sampled row chronology.
        return {
            "ratio": ratio,
            "X_raw": X_shared,
            "y_encoded": y_shared,
            "source_codes": source_shared,
            "row_orders": order_shared,
            "shared": True,
            "dashboard_source_observation": descriptor.get("dashboard_source_observation"),
            "synthetic_source_snapshot": descriptor.get("synthetic_source_snapshot"),
        }  # Return only the current ratio's shared mappings
    except BaseException:  # Release opened shared mappings when publication or reopening fails
        _runtime.close_feature_source_memmap(
            X_shared, "augmentation_X_raw"
        )  # Close the failed feature mapping without deleting coordinator backing
        _runtime.close_feature_source_memmap(
            y_shared, "augmentation_y_encoded"
        )  # Close the failed label mapping without deleting coordinator backing
        _runtime.close_feature_source_memmap(
            source_shared, "augmentation_source_codes"
        )  # Close source metadata on failure.
        _runtime.close_feature_source_memmap(order_shared, "augmentation_row_orders")  # Close row metadata on failure.
        raise  # Preserve the original ratio-resource failure
    finally:  # Release transient builder data and the global augmentation build lock under every outcome
        _runtime.cleanup_feature_process_ratio_data(
            frame_data
        )  # Drop a builder's full-source and sampled frame views immediately after safe spill
        build_lock.close()  # Release the process-safe build lock after descriptor publication or reopening


def cleanup_feature_process_ratio_data(
    ratio_data,
    *,
    _runtime,
):
    """
    Release one current augmentation ratio resource mapping.

    :param ratio_data: Current ratio resource mapping, or None.
    :return: None.
    """

    if ratio_data is not None:  # Clear only an active ratio mapping
        _runtime.close_feature_source_memmap(
            ratio_data.get("X_raw"), "augmentation_X_raw"
        )  # Close a current shared feature mapping without deleting coordinator backing
        _runtime.close_feature_source_memmap(
            ratio_data.get("y_encoded"), "augmentation_y_encoded"
        )  # Close a current shared label mapping without deleting coordinator backing
        _runtime.close_feature_source_memmap(
            ratio_data.get("source_codes"), "augmentation_source_codes"
        )  # Close compact source provenance.
        _runtime.close_feature_source_memmap(
            ratio_data.get("row_orders"), "augmentation_row_orders"
        )  # Close chronological metadata.
        ratio_data.clear()  # Drop sampled DataFrame and NumPy block views together
    _runtime.gc.collect()  # Reclaim ratio-specific memory before another ratio is loaded


def resolve_feature_process_worker_capacity(
    pending_by_feature,
    process_payload,
    *,
    _runtime,
):
    """
    Resolve safe simultaneous feature-process capacity from pending matrix dimensions and available memory.

    :param pending_by_feature: Cache-filtered task queues partitioned by feature set.
    :param process_payload: Small shared process payload with feature and matrix metadata.
    :return: Capacity decision and per-feature peak byte estimates.
    """

    pending_features = [
        feature_name for feature_name, queue_tasks in pending_by_feature.items() if queue_tasks
    ]  # Count only workers that can enter matrix-heavy execution
    memory_snapshot = (
        _runtime.psutil.virtual_memory()
    )  # Read one deterministic coordinator memory snapshot after shared-resource creation
    total_bytes = max(0, int(getattr(memory_snapshot, "total", 0)))  # Normalize total physical memory bytes
    available_bytes = max(
        0, int(getattr(memory_snapshot, "available", 0))
    )  # Normalize currently available memory bytes
    threshold_value = _runtime.get_memory_watcher_config(process_payload.get("config")).get(
        "system_memory_threshold_percent", 90
    )  # Read the existing operator-visible memory-pressure threshold
    threshold_percent = float(
        90 if threshold_value is None else threshold_value
    )  # Preserve the watcher default when configuration explicitly supplies no threshold
    threshold_percent = min(
        100.0, max(0.0, threshold_percent)
    )  # Bound malformed threshold values without adding another configuration surface
    reserve_bytes = int(
        total_bytes * (100.0 - threshold_percent) / 100.0
    )  # Preserve memory below the configured pressure threshold
    safe_available_bytes = max(
        0, available_bytes - reserve_bytes
    )  # Derive incremental capacity before the configured pressure boundary
    shared_resources = (
        process_payload.get("shared_resources") or {}
    )  # Read coordinator-owned source descriptors without opening any matrix
    train_descriptor = (
        shared_resources.get("X_train_scaled") or {}
    )  # Read training shape and dtype metadata when original work remains
    test_descriptor = (
        shared_resources.get("X_test_scaled") or {}
    )  # Read testing shape metadata when original work remains
    source_dtype = _runtime.np.dtype(
        train_descriptor.get("dtype", "float64")
    )  # Match scaled feature dtype or its established float64 fallback
    train_rows = int(
        (train_descriptor.get("shape") or [process_payload.get("expected_train_count", 0)])[0]
    )  # Resolve exact original training cardinality from metadata
    test_rows = int(
        (test_descriptor.get("shape") or [max(0, int(process_payload.get("original_sample_count", 0)) - train_rows)])[0]
    )  # Resolve exact original testing cardinality without opening data
    original_rows = int(
        process_payload.get("original_sample_count", train_rows + test_rows)
    )  # Preserve the cleaned original population used for ratio sampling
    input_feature_count = len(
        process_payload.get("input_feature_names", [])
    )  # Resolve full scaled width needed by every augmented transformation
    feature_metadata = process_payload.get(
        "feature_metadata_by_name", {}
    )  # Read feature-local output widths from small descriptors
    estimated_bytes_by_feature = {}  # Accumulate conservative matrix peaks for each pending worker

    for feature_name in pending_features:  # Estimate only workers that can allocate evaluation matrices
        feature_count = int(
            feature_metadata.get(feature_name, {}).get("feature_count", 0)
        )  # Resolve this worker's exact model input width
        original_matrix_bytes = (
            (train_rows + test_rows) * feature_count * source_dtype.itemsize
        )  # Count the complete original feature matrix touched by fitting and prediction
        if feature_name == "PCA Components":  # Include PCA dense output while its worker-owned memmap is persisted
            original_matrix_bytes *= (
                2  # Reserve simultaneous transformed output and backing-write residency conservatively
            )
        pending_ratios = [
            float(task["augmentation_ratio"])
            for task in pending_by_feature[feature_name]
            if task.get("augmentation_ratio") is not None
        ]  # Read only cache-miss augmented ratios in this feature queue
        maximum_ratio_rows = max(
            (max(1, int(round(ratio * original_rows))) for ratio in pending_ratios), default=0
        )  # Mirror deterministic augmentation sample sizing without loading rows
        augmented_matrix_bytes = (
            maximum_ratio_rows * (input_feature_count + feature_count) * source_dtype.itemsize
        )  # Reserve full scaling plus feature-specific transformation or selection
        estimated_bytes_by_feature[feature_name] = max(
            original_matrix_bytes, augmented_matrix_bytes
        )  # Retain this worker's largest pending matrix phase

    largest_worker_bytes = max(
        estimated_bytes_by_feature.values(), default=0
    )  # Resolve a conservative uniform admission weight
    pending_worker_count = len(pending_features)  # Count configured workers with uncached tasks
    pending_augmented_worker_count = sum(
        any(task.get("augmentation_ratio") is not None for task in pending_by_feature[feature_name])
        for feature_name in pending_features
    )  # Count workers that must deserialize persisted models outside matrix-byte estimates
    admitted_worker_count = (
        pending_worker_count
        if largest_worker_bytes == 0
        else max(1, min(pending_worker_count, safe_available_bytes // largest_worker_bytes))
    )  # Admit all metadata-only work or a capacity-bounded positive worker count
    hard_worker_cap = _runtime.gradient_feature_fit_cap(pending_by_feature, process_payload.get("config") or {})
    if hard_worker_cap is not None:
        admitted_worker_count = min(admitted_worker_count, hard_worker_cap)
    augmented_admitted_worker_count = min(
        1,
        pending_augmented_worker_count,
        # Serialize unbounded persisted-model deserialization and prediction memory while preserving original-data
        # concurrency
    )
    return {
        "pending_worker_count": pending_worker_count,
        "pending_augmented_worker_count": pending_augmented_worker_count,
        "admitted_worker_count": int(admitted_worker_count),
        "augmented_admitted_worker_count": augmented_admitted_worker_count,
        "total_bytes": total_bytes,
        "available_bytes": available_bytes,
        "reserve_bytes": reserve_bytes,
        "safe_available_bytes": safe_available_bytes,
        "largest_worker_bytes": largest_worker_bytes,
        "hard_worker_cap": hard_worker_cap,
        "estimated_bytes_by_feature": estimated_bytes_by_feature,
    }  # Return complete deterministic scheduling evidence


def log_feature_process_tree(
    process_records,
    *,
    _runtime,
):
    """
    Log coordinator child roles without treating auxiliary processes as feature workers.

    :param process_records: Started feature-worker process records.
    :return: Plain feature-worker and auxiliary process metadata.
    """

    feature_workers = []  # Accumulate authoritative configured feature-worker metadata
    feature_worker_pids = set()  # Track feature-worker PIDs for auxiliary exclusion
    for record in process_records:  # Log every configured feature worker from coordinator-owned process handles
        process = record["process"]  # Resolve started multiprocessing handle
        worker_record = {
            "role": "Feature Worker",
            "feature_set": record["feature_set"],
            "worker_key": record["worker_key"],
            "pid": int(process.pid),
            "ppid": _runtime.os.getpid(),
            "process_name": process.name,
        }  # Build small authoritative worker identity
        feature_workers.append(worker_record)  # Preserve feature worker separately from OS auxiliaries
        feature_worker_pids.add(int(process.pid))  # Exclude this PID from auxiliary detection
        print(
            f"[PROCESS TREE] Role=Feature Worker | Feature Set={record['feature_set']} | Worker"
            f" Key={record['worker_key']} | PID={process.pid} | PPID={_runtime.os.getpid()} | Process"
            f" Name={process.name}"
        )  # Emit explicit worker role and identity
    auxiliary_processes = []  # Accumulate direct coordinator children not assigned feature work
    try:  # Keep process-tree observability from affecting evaluation correctness
        direct_children = _runtime.psutil.Process(_runtime.os.getpid()).children(
            recursive=False
        )  # Inspect current direct OS children including resource tracker and watcher
    except (_runtime.psutil.Error, OSError) as error:  # Preserve execution when process inspection is restricted
        print(
            f"[PROCESS TREE] Auxiliary discovery unavailable: {error}"
        )  # Report observability limitation without changing workers
        direct_children = []  # Continue with authoritative feature-worker records only
    watcher_pid = (
        getattr(_runtime.MEMORY_WATCHER_PROCESS, "pid", None) if _runtime.MEMORY_WATCHER_PROCESS is not None else None
    )  # Resolve existing repository memory watcher identity when enabled
    for child in direct_children:  # Classify every non-feature direct child separately
        if int(child.pid) in feature_worker_pids:  # Skip already reported feature workers
            continue  # Move to next direct child
        try:  # Read small command metadata for role classification
            command_parts = child.cmdline()  # Resolve OS command line without executing anything
        except (_runtime.psutil.Error, OSError):  # Accept restricted command-line access
            command_parts = []  # Preserve PID-only auxiliary reporting
        command_text = " ".join(str(part) for part in command_parts)  # Build readable detached-log process identity
        role = (
            "Memory Watcher"
            if watcher_pid is not None and int(child.pid) == int(watcher_pid)
            else ("Python Resource Tracker" if "resource_tracker" in command_text else "Auxiliary Process")
        )  # Distinguish known repository and Python runtime auxiliaries
        auxiliary_record = {
            "role": role,
            "pid": int(child.pid),
            "ppid": _runtime.os.getpid(),
            "command": command_text,
        }  # Build small auxiliary metadata record
        auxiliary_processes.append(auxiliary_record)  # Preserve auxiliary identity outside feature-worker count
        print(
            f"[PROCESS TREE] Role={role} | PID={child.pid} | PPID={_runtime.os.getpid()} |"
            f" Command={command_text or 'Unavailable'}"
        )  # Emit auxiliary role without claiming feature evaluation
    print(
        f"[PROCESS TREE] Feature Workers={len(feature_workers)} | Auxiliary Direct Children={len(auxiliary_processes)}"
    )  # Summarize distinct process categories
    return {
        "feature_workers": feature_workers,
        "auxiliary_processes": auxiliary_processes,
    }  # Return small deterministic process-tree evidence
