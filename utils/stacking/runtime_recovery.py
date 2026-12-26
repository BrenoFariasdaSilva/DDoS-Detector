"""Runtime recovery implementation for stacking.

The structural runtime interface lists only the collaborators used by this
domain. The entry point remains their owner; lookups stay live so callbacks,
mutable process state, and tests retain their existing semantics.
"""

from collections.abc import Callable
from dataclasses import replace
import os
import sys
from typing import Any, List, Optional, Protocol

from utils.telegram_control import SkipCommand
from utils.stacking.run_selection import selected_run_ids


def _recovery_notice(kind: str, **fields: Any) -> None:
    """Keep recovery-event transport failures outside scientific control flow."""
    try:
        from utils.oom_notifications import emit_recovery_event

        emit_recovery_event(kind, **fields)
    except Exception:
        print('[OOM RECOVERY] Telegram notification failed', file=sys.stderr, flush=True)


class RuntimeRecoveryRuntime(Protocol):
    """Structural contract for live domain collaborators."""

    AUTO_RESTART_ATTEMPT_ENV: Any
    BackgroundColors: Any
    COOPERATIVE_CANCEL_CLASSIFIERS: Any
    OOM_RESTART_SCHEDULED: Any
    Path: Any
    REGISTRY_ACTIVE: Any
    REGISTRY_COMPLETED: Any
    REGISTRY_FAILED: Any
    REGISTRY_SKIPPED: Any
    REGISTRY_STARTING: Any
    RUNTIME_COMBINATION_REGISTRY: Any
    SKIP_RULE_CLASSIFIER_ALIASES: Any
    SKIP_RULE_FEATURE_ALIASES: Any
    SKIP_RULE_HYPERPARAMETER_ALIASES: Any
    STACKING_FAILURE_TELEGRAM_IDENTITIES: Any
    Style: Any
    TELEGRAM_BOT: Any
    __file__: Any
    build_alias_lookup: Any
    build_exact_oom_skip_rule: Any
    build_failure_combination_details: Callable[..., Any]
    build_stacking_failure_notification: Callable[..., Any]
    canonicalize_skip_rule_text: Callable[..., Any]
    compile_skip_combination_rules: Any
    datetime: Any
    describe_process_exit_signal: Callable[..., Any]
    feature_process_active_cancel_supported: Callable[..., Any]
    format_failure_combination_details: Callable[..., Any]
    format_skip_ack: Any
    get_current_experiment_run: Callable[..., Any]
    handle_feature_process_runtime_skip_message: Callable[..., Any]
    hashlib: Any
    mark_feature_process_runtime_skip: Callable[..., Any]
    normalize_plan_augmentation_ratio: Any
    next_restart_attempt: Any
    oom_kill_delta: Any
    os: Any
    parse_skip_command: Any
    platform: Any
    psutil: Any
    resolve_runtime_skip_command_target: Callable[..., Any]
    resolve_restart_policy: Any
    schedule_detached_restart: Any
    send_telegram_message: Any
    signal: Any
    traceback: Any
    transform_argv_with_skip_rule: Any


def describe_process_exit_signal(
    exitcode,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """
    Resolve a negative multiprocessing exit code to a signal name.

    :param exitcode: Child process exit code, or None when unavailable.
    :return: Signal name when determinable, otherwise None.
    """

    if exitcode is None or int(exitcode) >= 0:  # Reject absent or non-signal exits.
        return None  # Return no signal name.
    try:  # Resolve the POSIX signal number through the standard library.
        return _runtime.signal.Signals(abs(int(exitcode))).name  # Return canonical signal name such as SIGKILL.
    except ValueError:  # Preserve reporting when Python does not know the signal number.
        return f"Signal {abs(int(exitcode))}"  # Return numeric signal fallback.


def capture_stacking_resource_diagnostics(
    context,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """
    Capture failure-time resource diagnostics from the coordinator process.

    :param context: Optional failure metadata gathered by the coordinator.
    :return: Resource diagnostic mapping with only facts available to this process.
    """

    context = context or {}  # Normalize absent context to an empty mapping.
    failure = context.get("failure") or {}  # Read child failure metadata when available.
    diagnostics = {
        "timestamp": _runtime.datetime.datetime.now().isoformat(timespec="seconds"),
        "coordinator_pid": _runtime.os.getpid(),
        "child_pid": failure.get("pid") or failure.get("child_pid") or context.get("child_pid"),
    }  # Start with process identities available after child death.
    try:  # Read current system RAM counters through psutil.
        virtual_memory = _runtime.psutil.virtual_memory()  # Capture current virtual-memory state.
        diagnostics["system_memory"] = {
            "total": int(getattr(virtual_memory, "total", 0)),
            "available": int(getattr(virtual_memory, "available", 0)),
            "used": int(getattr(virtual_memory, "used", 0)),
            "percent": float(getattr(virtual_memory, "percent", 0.0)),
        }  # Store compact RAM counters.
    except Exception as exc:  # Preserve resource diagnostics when psutil memory reading fails.
        diagnostics["system_memory_error"] = str(exc)  # Store psutil RAM failure text.
    try:  # Read current swap counters through psutil.
        swap_memory = _runtime.psutil.swap_memory()  # Capture current swap state.
        diagnostics["system_swap"] = {
            "total": int(getattr(swap_memory, "total", 0)),
            "used": int(getattr(swap_memory, "used", 0)),
            "free": int(getattr(swap_memory, "free", 0)),
            "percent": float(getattr(swap_memory, "percent", 0.0)),
        }  # Store compact swap counters.
    except Exception as exc:  # Preserve resource diagnostics when psutil swap reading fails.
        diagnostics["system_swap_error"] = str(exc)  # Store psutil swap failure text.
    try:  # Read coordinator process counters still available after child death.
        process_memory = _runtime.psutil.Process(_runtime.os.getpid()).memory_info()  # Capture coordinator RSS and VMS.
        diagnostics["coordinator_memory"] = {
            "rss": int(getattr(process_memory, "rss", 0)),
            "vms": int(getattr(process_memory, "vms", 0)),
        }  # Store compact coordinator counters.
    except Exception as exc:  # Preserve resource diagnostics when process reading fails.
        diagnostics["coordinator_memory_error"] = str(exc)  # Store process counter failure text.
    cgroup_dirs = []  # Collect Linux cgroup directories visible from this process.
    try:  # Resolve cgroup v2 directory from /proc when available.
        with open("/proc/self/cgroup", "r", encoding="utf-8") as cgroup_file:  # Open current process cgroup membership.
            for line in cgroup_file:  # Parse every membership line.
                relative_path = line.strip().split(":")[-1].lstrip("/")  # Extract the cgroup-relative path.
                cgroup_dir = (
                    _runtime.Path("/sys/fs/cgroup") / relative_path
                    if relative_path
                    else _runtime.Path("/sys/fs/cgroup")
                )  # Resolve the visible cgroup directory.
                if cgroup_dir not in cgroup_dirs:  # Avoid duplicate cgroup directory reads.
                    cgroup_dirs.append(cgroup_dir)  # Record one cgroup directory.
    except Exception as exc:  # Preserve resource diagnostics when /proc cgroup data is unavailable.
        diagnostics["cgroup_membership_error"] = str(exc)  # Store cgroup membership failure text.
    if (
        _runtime.Path("/sys/fs/cgroup").is_dir() and _runtime.Path("/sys/fs/cgroup") not in cgroup_dirs
    ):  # Include the root cgroup directory when visible.
        cgroup_dirs.append(_runtime.Path("/sys/fs/cgroup"))  # Record the root cgroup directory.
    cgroup_values = {}  # Collect readable cgroup memory and process limit files.
    for cgroup_dir in cgroup_dirs:  # Read every visible cgroup directory.
        for filename in (
            "memory.current",
            "memory.max",
            "memory.high",
            "memory.events",
            "memory.events.local",
            "memory.swap.current",
            "memory.swap.max",
            "pids.current",
            "pids.max",
        ):  # Limit reads to small diagnostic files.
            file_path = cgroup_dir / filename  # Resolve the cgroup diagnostic file path.
            if not file_path.is_file():  # Skip files absent from this cgroup version.
                continue  # Move to the next diagnostic file.
            try:  # Read one small cgroup diagnostic file.
                cgroup_values[f"{cgroup_dir}:{filename}"] = file_path.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()  # Store exact cgroup file content.
            except Exception as exc:  # Preserve other readable cgroup facts if one file fails.
                cgroup_values[f"{cgroup_dir}:{filename}:error"] = str(exc)  # Store per-file read failure text.
    if cgroup_values:  # Include cgroup data only when at least one fact is available.
        diagnostics["cgroup"] = cgroup_values  # Store visible cgroup counters and events.
    return diagnostics  # Return available diagnostics without inferring a root cause.


def build_stacking_failure_notification(
    category,
    exception,
    context,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """
    Build one contextual stacking failure notification.

    :param category: Failure category owned by the reporting layer.
    :param exception: Original exception object when available.
    :param context: Optional failure metadata gathered by the reporter.
    :return: Human-readable Telegram message body.
    """

    context = context or {}  # Normalize missing context to an empty mapping.
    failure = context.get("failure") or {}  # Read worker failure metadata when available.
    task = context.get("task") or {}  # Read task metadata when available.
    process_payload = context.get("process_payload") or {}  # Read scheduler payload metadata when available.
    status_snapshot = context.get("status_snapshot")  # Read coordinator status when available.
    exception_type = failure.get("exception_type") or (
        type(exception).__name__ if exception is not None else None
    )  # Resolve most specific exception class.
    exception_message = failure.get("error") or (
        str(exception) if exception is not None else None
    )  # Resolve most specific failure text.
    exitcode = failure.get("exitcode")  # Read child exit code when available.
    signal_name = failure.get("signal_name") or _runtime.describe_process_exit_signal(
        exitcode
    )  # Resolve POSIX signal name for negative exits.
    traceback_text = failure.get("traceback") or context.get(
        "traceback"
    )  # Read serialized traceback supplied by worker or reporter.
    if traceback_text is None and exception is not None:  # Format traceback only when the object carries one.
        traceback_text = "".join(
            _runtime.traceback.format_exception(type(exception), exception, exception.__traceback__)
        )  # Preserve original traceback text.
    feature_set_name = (
        context.get("feature_set") or failure.get("feature_set") or task.get("feature_set")
    )  # Resolve feature-set identity from richest source.
    classifier_name = (
        context.get("classifier") or failure.get("classifier") or task.get("classifier_name")
    )  # Resolve classifier identity when available.
    hyperparameter_mode = (
        context.get("hyperparameter_mode")
        or failure.get("hyperparameter_mode")
        or (
            "Optimized Hyperparameters"
            if task.get("hyperparameters_enabled")
            else ("Default Hyperparameters" if "hyperparameters_enabled" in task else None)
        )
    )  # Resolve HP mode without inventing absent task metadata.
    run_index = (
        context.get("run_index")
        or failure.get("run_index")
        or task.get("experiment_run")
        or _runtime.get_current_experiment_run(process_payload.get("config"))
        if (
            context.get("run_index")
            or failure.get("run_index")
            or task.get("experiment_run")
            or process_payload.get("config")
        )
        else None
    )  # Resolve run index from explicit context or config.
    global_id = (
        context.get("global_id") or failure.get("global_id") or task.get("global_id")
    )  # Resolve global combination identity.
    local_id = (
        context.get("local_id") or failure.get("local_id") or task.get("feature_local_position")
    )  # Resolve local combination identity.
    local_total = task.get("feature_local_total")  # Resolve local denominator when available.
    dataset_value = (
        context.get("dataset_path")
        or context.get("dataset")
        or process_payload.get("file")
        or process_payload.get("cache_ref_file")
    )  # Resolve dataset identity from payload or caller.
    execution_mode = (
        context.get("execution_mode")
        or process_payload.get("execution_mode")
        or (process_payload.get("config") or {}).get("execution", {}).get("execution_mode")
    )  # Resolve execution mode from payload or config.
    resource_diagnostics = context.get(
        "resource_diagnostics"
    )  # Read failure-time resource facts when supplied by the coordinator.
    oom_restart = (
        context.get("oom_restart") or {}
    )  # Read OOM restart decision metadata when supplied by the coordinator.
    lines = [
        "[STACKING FAILURE]",
        f"Failure category: {category}",
    ]  # Start report using existing plain Telegram text style.
    combination_detail_lines = _runtime.format_failure_combination_details(
        task
    )  # Format complete failing-combination metadata when available.
    lines.extend(combination_detail_lines)  # Add complete failing-combination metadata when available.
    fallback_combination_fields = (
        []
        if combination_detail_lines
        else [
            ("Feature set", feature_set_name),
            ("Classifier", classifier_name),
            ("Hyperparameter mode", hyperparameter_mode),
            ("Run index", run_index),
            ("Global combination ID", global_id),
            (
                "Local combination ID",
                f"{local_id}/{local_total}" if local_id is not None and local_total is not None else local_id,
            ),
        ]
    )  # Use legacy partial fields only when no task exists.
    oom_restart_fields = (
        [
            ("Confirmed OOM", oom_restart.get("confirmed_oom")),
            ("Generated exact skip rule", oom_restart.get("generated_skip_rule")),
            ("Automatic restart enabled", oom_restart.get("auto_restart_enabled")),
            ("Restart scheduled", oom_restart.get("restart_scheduled")),
            ("Restart reason", oom_restart.get("restart_reason")),
            ("Previous skip-rule count", oom_restart.get("previous_skip_count")),
            ("Updated skip-rule count", oom_restart.get("updated_skip_count")),
            ("Command source", oom_restart.get("command_source")),
            ("Restart attempt", oom_restart.get("restart_attempt")),
        ]
        if isinstance(oom_restart, dict)
        else []
    )  # Collect restart fields without exposing shell commands.
    optional_fields = [
        ("Exception class", exception_type),
        ("Exception message", exception_message),
        ("Child exit code", exitcode),
        ("Signal", signal_name),
        ("Child PID", failure.get("pid") or failure.get("child_pid") or context.get("child_pid")),
        *fallback_combination_fields,
        *oom_restart_fields,
        ("Dataset", dataset_value),
        ("Execution mode", execution_mode),
        ("Coordinator status", status_snapshot.get("global") if isinstance(status_snapshot, dict) else None),
        ("Per-feature status", status_snapshot.get("features") if isinstance(status_snapshot, dict) else None),
        ("Resource diagnostics", resource_diagnostics),
        ("Transport exception", context.get("transport_exception")),
    ]  # Collect factual fields only.
    lines.extend(
        f"{name}: {value}" for name, value in optional_fields if value is not None
    )  # Add only metadata actually available.
    lines.append(f"Host: {_runtime.platform.node() or 'unknown'}")  # Add current host identity.
    lines.append(f"Operating system: {_runtime.platform.platform()}")  # Add current operating-system identity.
    lines.append(
        f"Timestamp: {_runtime.datetime.datetime.now().isoformat(timespec='seconds')}"
    )  # Add local wall-clock failure timestamp.
    if traceback_text:  # Include traceback when available.
        lines.extend(["Traceback:", str(traceback_text)])  # Preserve traceback body after structured metadata.
    return "\n".join(lines)  # Return a single Telegram body.


def build_failure_combination_details(
    task,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """
    Build full failing-combination details from authoritative task metadata.

    :param task: Authoritative feature-process task descriptor.
    :return: Human-readable combination detail mapping.
    """

    if not isinstance(task, dict):  # Reject absent task metadata.
        return {}  # Return no combination details.
    augmentation_ratio = _runtime.normalize_plan_augmentation_ratio(
        task.get("augmentation_ratio")
    )  # Normalize ratio exactly like skip-combination rules.
    return {
        "Feature set": task.get("feature_set"),
        "Classifier": task.get("classifier_name"),
        "Hyperparameter mode": (
            "Optimized Hyperparameters" if task.get("hyperparameters_enabled") else "Default Hyperparameters"
        ),
        "Data augmentation": "Off" if augmentation_ratio == 0 else "On",
        "Data augmentation ratio": augmentation_ratio,
        "Run index": task.get("experiment_run"),
        "Global combination ID": (
            f"{task.get('global_id')}/{task.get('canonical_total') or task.get('total_combinations')}"
            if task.get("global_id") is not None
            else None
        ),
        "Local combination ID": (
            f"{task.get('feature_local_position')}/{task.get('feature_local_total')}"
            if task.get("feature_local_position") is not None and task.get("feature_local_total") is not None
            else task.get("feature_local_position")
        ),
    }  # Return complete display fields.


def format_failure_combination_details(
    task,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """
    Format full failing-combination details.

    :param task: Authoritative feature-process task descriptor.
    :return: Detail lines for logs and Telegram.
    """

    details = _runtime.build_failure_combination_details(task)  # Build normalized detail mapping.
    return [f"{name}: {value}" for name, value in details.items() if value is not None]  # Return populated lines only.


def canonicalize_skip_rule_text(
    rule_text,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """
    Canonicalize one skip rule through the existing parser.

    :param rule_text: Raw skip rule text.
    :return: Canonical skip rule text.
    """

    alias_lookup = _runtime.build_alias_lookup(
        _runtime.SKIP_RULE_FEATURE_ALIASES,
        _runtime.SKIP_RULE_CLASSIFIER_ALIASES,
        _runtime.SKIP_RULE_HYPERPARAMETER_ALIASES,
    )  # Build parser aliases from runtime registries.
    return _runtime.compile_skip_combination_rules([rule_text], "OOM restart", alias_lookup)[
        0
    ].canonical  # Return parser canonical form.


def schedule_oom_restart_if_needed(
    failure,
    task,
    process_payload,
    failure_context,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """
    Schedule one exact OOM restart when safe.

    :param failure: Worker failure metadata.
    :param task: Authoritative failed task metadata.
    :param process_payload: Persistent worker coordinator payload.
    :param failure_context: Failure context sent to Telegram.
    :return: OOM restart decision metadata.
    """

    config = process_payload.get("config", {}) if isinstance(process_payload, dict) else {}
    config = config if isinstance(config, dict) else {}
    try:
        policy = _runtime.resolve_restart_policy(config, "stacking")
        policy_error = None
    except ValueError as exc:
        policy = None
        policy_error = str(exc)
    enabled = bool(policy and policy.enabled)
    decision: dict[str, object] = {
        "confirmed_oom": "No",
        "generated_skip_rule": "unavailable",
        "auto_restart_enabled": "Yes" if enabled else "No",
        "restart_scheduled": "No",
        "restart_reason": "not evaluated",
        "previous_skip_count": (
            len(tuple(config.get("stacking", {}).get("compiled_skip_combinations", ())))
            if isinstance(config, dict)
            else 0
        ),
        "updated_skip_count": None,
        "command_source": "unavailable",
        "restart_attempt": "unavailable",
    }  # Start complete decision payload.
    try:
        current_attempt = int(_runtime.os.environ.get(_runtime.AUTO_RESTART_ATTEMPT_ENV, '0'))
    except (TypeError, ValueError):
        current_attempt = None
    notice_fields = {
        'script': 'stacking',
        'process_role': 'Persistent feature-set worker',
        'attempt': current_attempt,
        'max_attempts': policy.max_restart_attempts if policy is not None else None,
        'previous_pid': failure.get('child_pid') or failure.get('pid'),
    }
    scheduled_delay: float | None = None
    exitcode = failure.get("exitcode")  # Read exact process exit code.
    signal_name = failure.get("signal_name")  # Read resolved signal name.
    if policy_error:
        decision["restart_reason"] = policy_error
    elif not enabled:  # Respect disabled auto-restart setting.
        decision["restart_reason"] = "automatic OOM restart disabled"  # Store no-restart reason.
    elif _runtime.OOM_RESTART_SCHEDULED:  # Prevent duplicate scheduling from repeated failure paths.
        decision["restart_reason"] = "restart already scheduled by this coordinator"  # Store no-restart reason.
    elif failure.get("intentional_shutdown"):  # Reject worker exits caused by intentional coordinator shutdown.
        decision["restart_reason"] = "worker shutdown was intentional"  # Store no-restart reason.
    elif not (exitcode == -9 or signal_name == "SIGKILL"):  # Require conclusive kill signal before OOM evidence.
        decision["restart_reason"] = "worker exit was not SIGKILL"  # Store no-restart reason.
    else:  # Continue only for killed persistent worker.
        oom_delta = _runtime.oom_kill_delta(
            process_payload.get("oom_kill_baseline")
        )  # Compare fresh cgroup OOM counters against baseline.
        victim = failure.get('oom_victim_evidence', {})
        attributed = (
            isinstance(victim, dict)
            and victim.get('confirmed') is True
            and type(failure.get('child_pid')) is int
            and victim.get('victim_pid') == failure['child_pid']
        )
        confirmed = bool(oom_delta.get('confirmed') and attributed)
        decision["confirmed_oom"] = "Yes" if confirmed else "No"  # Record attributable OOM confirmation.
        decision["oom_delta"] = oom_delta  # Preserve counter evidence for local logs.
        decision['oom_victim_evidence'] = victim
        if not confirmed:
            decision["restart_reason"] = (
                'no fresh cgroup oom_kill delta'
                if not oom_delta.get('confirmed')
                else 'no attributable worker OOM victim evidence'
            )
        elif len(selected_run_ids(config)) > 1:
            # The feature worker restart protocol only encodes four dimensions.
            # Appending its skip rule would suppress valid work on every sibling.
            decision["restart_reason"] = "cannot scope a feature-worker OOM skip rule to one selected run"
        else:  # Continue only after fresh OOM evidence.
            _recovery_notice(
                'confirmed_oom',
                **notice_fields,
                evidence='kernel_oom_victim',
                reason='confirmed cgroup OOM interruption of a persistent Stacking worker',
            )
            rule_result = _runtime.build_exact_oom_skip_rule(
                task,
                _runtime.SKIP_RULE_FEATURE_ALIASES,
                _runtime.SKIP_RULE_CLASSIFIER_ALIASES,
                _runtime.SKIP_RULE_HYPERPARAMETER_ALIASES,
            )  # Build exact four-dimensional skip rule.
            if not rule_result.get("ok"):  # Abort when required fields are missing.
                decision["restart_reason"] = (  # Store missing metadata reason.
                    f"missing required rule field(s): {', '.join(rule_result.get('missing', []))}"
                )
            else:  # Continue with exact generated rule.
                generated_rule = str(rule_result["rule"])  # Read exact generated rule.
                generated_canonical = _runtime.canonicalize_skip_rule_text(
                    generated_rule
                )  # Canonicalize generated rule through existing parser.
                decision["generated_skip_rule"] = generated_rule  # Store exact generated rule.
                existing_rules = (
                    tuple(config.get("stacking", {}).get("compiled_skip_combinations", ()))
                    if isinstance(config, dict)
                    else ()
                )  # Read effective compiled rules.
                existing_canonical = {rule.canonical for rule in existing_rules}  # Build canonical duplicate set.
                command_result = (
                    process_payload.get("launch_command")
                    if isinstance(process_payload.get("launch_command"), dict)
                    else {"ok": False, "reason": "launch command not captured"}
                )  # Read pre-worker command recovery.
                decision["command_source"] = command_result.get("source")  # Store command source.
                restart_argv = command_result.get("argv")
                restart_cwd = command_result.get("cwd")
                if (
                    not command_result.get("ok")
                    or not isinstance(restart_argv, list)
                    or not isinstance(restart_cwd, str)
                ):  # Abort when no exact execution context is available.
                    decision["restart_reason"] = (
                        command_result.get("reason") or "launch command unavailable"
                    )  # Store command failure reason.
                else:  # Transform recovered command.
                    transform = _runtime.transform_argv_with_skip_rule(
                        list(restart_argv),
                        generated_rule,
                        (
                            list(config.get("stacking", {}).get("skip_combinations", []))
                            if isinstance(config, dict)
                            else []
                        ),
                        generated_canonical,
                        existing_canonical,
                        _runtime.canonicalize_skip_rule_text,
                    )  # Append exact rule while preserving existing rules.
                    decision["previous_skip_count"] = transform.get("previous_skip_count")  # Store previous count.
                    decision["updated_skip_count"] = transform.get("updated_skip_count")  # Store updated count.
                    decision["only_skip_args_changed"] = transform.get(
                        "only_skip_args_changed"
                    )  # Store transformation proof.
                    if not transform.get("ok"):  # Abort unsafe or duplicate transformation.
                        decision["restart_reason"] = transform.get("reason")  # Store transform reason.
                    else:  # Schedule detached restart.
                        assert policy is not None
                        try:
                            attempt = _runtime.next_restart_attempt(
                                _runtime.os.environ.get(_runtime.AUTO_RESTART_ATTEMPT_ENV), policy.max_restart_attempts
                            )
                        except ValueError as exc:
                            decision["restart_reason"] = str(exc)
                        else:
                            if attempt is None:
                                decision["restart_reason"] = "maximum OOM restart attempts exhausted"
                            else:
                                scheduled_delay = policy.delay_for(attempt)
                                try:
                                    scheduled = _runtime.schedule_detached_restart(
                                        list(transform["updated_argv"]), restart_cwd, attempt, scheduled_delay
                                    )  # Launch detached waiter.
                                except Exception:
                                    _recovery_notice(
                                        'restart_failed',
                                        **notice_fields,
                                        reason='OOM restart could not be scheduled',
                                    )
                                    raise
                                _runtime.OOM_RESTART_SCHEDULED = (
                                    True  # Prevent duplicate scheduling by this coordinator.
                                )
                                decision["restart_scheduled"] = "Yes"  # Report successful scheduling.
                                decision["restart_reason"] = "scheduled"  # Store successful reason.
                                decision["restart_attempt"] = scheduled.get("attempt")  # Store attempt number.
                                decision["launcher_pid"] = scheduled.get("pid")  # Store detached launcher PID.
    decision["updated_skip_count"] = (
        decision["updated_skip_count"]
        if decision["updated_skip_count"] is not None
        else decision["previous_skip_count"]
    )  # Fill updated count for no-restart paths.
    failure_context["oom_restart"] = decision  # Attach decision to Telegram failure context.
    if decision['confirmed_oom'] == 'Yes':
        if decision['restart_scheduled'] == 'Yes':
            _recovery_notice(
                'restart_scheduled',
                **notice_fields,
                next_attempt=decision['restart_attempt'],
                delay_seconds=scheduled_delay,
                reason='confirmed OOM; exact skip-rule restart scheduled',
                exact_skip_rule=decision['generated_skip_rule'],
            )
        elif decision['restart_reason'] == 'maximum OOM restart attempts exhausted':
            _recovery_notice('retry_exhausted', **notice_fields, reason=decision['restart_reason'])
        else:
            _recovery_notice('launch_refused', **notice_fields, reason=decision['restart_reason'])
    log_labels = {
        "confirmed_oom": "Confirmed OOM",
        "generated_skip_rule": "Generated exact skip rule",
        "auto_restart_enabled": "Automatic restart enabled",
        "restart_scheduled": "Restart scheduled",
        "restart_reason": "Restart reason",
        "previous_skip_count": "Previous skip-rule count",
        "updated_skip_count": "Updated skip-rule count",
        "command_source": "Command source",
        "restart_attempt": "Restart attempt",
    }  # Preserve user-facing restart field names.
    for label, display_name in log_labels.items():  # Emit required local restart fields.
        print(f"[OOM RESTART] {display_name}: {decision.get(label)}")  # Log one restart decision field.
    return decision  # Return decision metadata.


def log_pipeline_failure(error: BaseException, *, fatal: bool = False) -> None:
    """Leave the admission traceback and one diagnosis to the CLI boundary."""
    from utils.stacking.run_budget import AdmissionError

    if isinstance(error, AdmissionError):
        if not fatal:
            return
        import traceback

        print("Traceback (most recent call last):")
        traceback.print_tb(error.__traceback__, file=sys.stdout)
    print(f"Fatal error: {error}" if fatal else str(error))


def report_stacking_execution_failure(
    category,
    exception,
    context,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """
    Report one unexpected stacking execution failure through Telegram.

    :param category: Failure category owned by the reporting layer.
    :param exception: Original exception object when available.
    :param context: Optional failure metadata gathered by the reporter.
    :return: True when this process attempted Telegram delivery for this failure.
    """

    if isinstance(exception, SystemExit) and getattr(exception, "code", None) in (
        None,
        0,
    ):  # Skip successful CLI exits such as --help.
        return False  # Preserve expected SystemExit success flow.
    context = context or {}  # Normalize absent context.
    existing_identity = (
        getattr(exception, "stacking_failure_telegram_identity", None) if exception is not None else None
    )  # Reuse identity attached during an earlier re-raise.
    raw_identity = repr(
        (
            category,
            type(exception).__name__ if exception is not None else None,
            str(exception) if exception is not None else None,
            context.get("failure"),
            context.get("global_id"),
            context.get("feature_set"),
            context.get("classifier"),
            context.get("child_pid"),
        )
    )  # Build stable factual failure identity.
    failure_identity = (
        existing_identity or _runtime.hashlib.sha256(raw_identity.encode("utf-8", errors="replace")).hexdigest()
    )  # Hash bulky context into compact de-duplication identity.
    if (
        failure_identity in _runtime.STACKING_FAILURE_TELEGRAM_IDENTITIES
    ):  # Suppress the same exception bubbling through outer layers.
        return False  # Report no new delivery attempt.
    _runtime.STACKING_FAILURE_TELEGRAM_IDENTITIES.add(
        failure_identity
    )  # Reserve identity before external Telegram I/O.
    if exception is not None:  # Persist identity on the exception object for re-raise layers in this process.
        try:  # Some BaseException instances may reject attribute assignment.
            setattr(
                exception, "stacking_failure_telegram_identity", failure_identity
            )  # Mark this exact exception as already reported.
        except Exception:  # Preserve failure propagation when attribute assignment is unavailable.
            pass  # Continue with process-local set de-duplication.
    try:
        from utils.oom_notifications import START_REASON_ENV
        from utils.oom_supervisor import MEMORY_ERROR_EXIT, SUPERVISED_ENV, is_memory_exhaustion

        oom_decision = context.get('oom_restart', {})
        explained_oom = isinstance(oom_decision, dict) and oom_decision.get('confirmed_oom') == 'Yes'
        allocation_exit = (
            isinstance(exception, SystemExit)
            and exception.code == MEMORY_ERROR_EXIT
            and is_memory_exhaustion(exception.__cause__)
        )
        if (
            os.environ.get(START_REASON_ENV) in {'oom', 'boot'}
            and not getattr(_runtime, 'OOM_RESTART_SCHEDULED', False)
            and not explained_oom
            and not (os.environ.get(SUPERVISED_ENV) == '1' and (is_memory_exhaustion(exception) or allocation_exit))
        ):
            _recovery_notice('unrecoverable_failure', script='stacking', reason='recovered Stacking execution failed')
    except Exception:
        print('[OOM RECOVERY] Telegram notification failed', file=sys.stderr, flush=True)
    try:  # Isolate Telegram transport from the original stacking failure.
        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT, _runtime.build_stacking_failure_notification(category, exception, context)
        )  # Reuse the existing Telegram delivery path.
    except Exception as telegram_error:  # Preserve the original error when patched or alternate senders raise.
        print(
            f"{_runtime.BackgroundColors.YELLOW}Telegram failure notification failed:"
            f" {telegram_error}{_runtime.Style.RESET_ALL}"
        )  # Log Telegram transport failure without replacing the primary error.
    return True  # Report that this failure consumed its local delivery attempt.


def create_feature_process_runtime_skip_state(process_context: Any, tasks: List[dict]) -> dict:
    """Create spawn-safe runtime skip flags indexed by real global combination ID."""

    max_global_id = max((int(task["global_id"]) for task in tasks if task.get("global_id") is not None), default=0)
    return {"lock": process_context.RLock(), "flags": process_context.Array("b", [0] * (max_global_id + 1), lock=False)}


def mark_feature_process_runtime_skip(skip_state: Optional[dict], global_id: Optional[int]) -> bool:
    """Mark one pending global ID as runtime-skipped for worker-side checks."""

    if skip_state is None or global_id is None:
        return False
    flags = skip_state["flags"]
    global_index = int(global_id)
    if global_index < 0 or global_index >= len(flags):
        return False
    with skip_state["lock"]:
        flags[global_index] = 1
    return True


def feature_process_runtime_skip_requested(task: dict, process_payload: dict) -> bool:
    """Return whether Telegram control marked this task skipped before fitting."""

    skip_state = process_payload.get("runtime_skip_state")
    if skip_state is None:
        return False
    global_index = int(task.get("global_id", 0))
    flags = skip_state["flags"]
    if global_index < 0 or global_index >= len(flags):
        return False
    with skip_state["lock"]:
        return bool(flags[global_index])


def feature_process_active_cancel_supported(
    task,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """Return whether active skip can safely abort this task at public boundaries."""

    if task.get("augmentation_ratio") is not None:
        return True
    return task.get("classifier_name") in _runtime.COOPERATIVE_CANCEL_CLASSIFIERS


class SkipRegistry(Protocol):
    """Only the read operations needed for resolving an incoming skip command."""

    def get(self, execution_id: str, global_id: int) -> dict[str, Any] | None: ...

    def find_by_metadata(self, execution_id: str, metadata: dict[str, Any]) -> list[dict[str, Any]]: ...


def resolve_runtime_skip_command_target(
    command: SkipCommand,
    execution_id: str,
    *,
    registry: SkipRegistry,
) -> tuple[dict[str, Any] | None, str]:
    """Resolve one parsed skip command against the current execution registry."""

    if command.execution_id != execution_id:
        return None, "foreign_execution"
    if command.combination_id is not None:
        target = registry.get(execution_id, command.combination_id)
        return target, "not_found" if target is None else "matched"
    matches = registry.find_by_metadata(execution_id, command.metadata or {})
    if not matches:
        return None, "not_found"
    if len(matches) > 1:
        return {"matches": matches}, "ambiguous"
    return matches[0], "matched"


def handle_feature_process_runtime_skip_message(
    message,
    execution_id,
    skip_state,
    active_cancel_global_ids,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """Handle one configured-chat Telegram skip command for pending or safely cancellable active combinations."""

    def reply(bot, text):
        if '_shared_session' in message:
            bot.complete_inbound_message(message, reply=text)
        else:
            _runtime.send_telegram_message(bot, text)

    text = str(message.get("text", "")).strip()
    if not text.startswith("skip "):
        if '_shared_session' in message:
            _runtime.TELEGRAM_BOT.complete_inbound_message(message)
        return
    try:
        command = _runtime.parse_skip_command(text)
        if '_shared_session' in message and command.execution_id == execution_id.upper():
            # Preserve the exact registry key assigned by the OOM or boot supervisor.
            command = replace(command, execution_id=execution_id)
        target, outcome = _runtime.resolve_runtime_skip_command_target(command, execution_id)
        if outcome == "foreign_execution":
            return
        if outcome == "not_found":
            reply(
                _runtime.TELEGRAM_BOT,
                _runtime.format_skip_ack("Unknown combination", command.execution_id, command.combination_id),
            )
            return
        if outcome == "ambiguous":
            reply(
                _runtime.TELEGRAM_BOT,
                _runtime.format_skip_ack(
                    "Ambiguous metadata target", command.execution_id, detail="Use combination=<global_id>"
                ),
            )
            return
        global_id = int(target["global_combination_id"])
        lifecycle_state = target.get("lifecycle_state")
        if lifecycle_state == _runtime.REGISTRY_SKIPPED:
            reply(_runtime.TELEGRAM_BOT, _runtime.format_skip_ack("Already skipped", execution_id, global_id))
            return
        if lifecycle_state == _runtime.REGISTRY_COMPLETED:
            reply(_runtime.TELEGRAM_BOT, _runtime.format_skip_ack("Already completed", execution_id, global_id))
            return
        if lifecycle_state == _runtime.REGISTRY_FAILED:
            reply(_runtime.TELEGRAM_BOT, _runtime.format_skip_ack("Already failed", execution_id, global_id))
            return
        if active_cancel_global_ids is not None and global_id in active_cancel_global_ids:
            reply(_runtime.TELEGRAM_BOT, _runtime.format_skip_ack("Cancellation in progress", execution_id, global_id))
            return
        if lifecycle_state in {_runtime.REGISTRY_STARTING, _runtime.REGISTRY_ACTIVE}:
            if lifecycle_state == _runtime.REGISTRY_ACTIVE and not _runtime.feature_process_active_cancel_supported(
                target
            ):
                reply(
                    _runtime.TELEGRAM_BOT,
                    _runtime.format_skip_ack(
                        "Unsupported immediate cancellation", execution_id, global_id, detail="Execution continuing"
                    ),
                )
                return
            if not _runtime.mark_feature_process_runtime_skip(skip_state, global_id):
                reply(
                    _runtime.TELEGRAM_BOT,
                    _runtime.format_skip_ack(
                        "Internal cancellation failure", execution_id, global_id, detail="Execution continuing"
                    ),
                )
                return
            if active_cancel_global_ids is not None:
                active_cancel_global_ids.add(global_id)
            _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
                execution_id,
                global_id,
                _runtime.REGISTRY_SKIPPED,
                worker_pid=target.get("worker_pid"),
                last_event="telegram_active_cancel_requested",
            )
            reply(
                _runtime.TELEGRAM_BOT,
                _runtime.format_skip_ack(
                    "Cancellation accepted", execution_id, global_id, detail="Cancellation in progress"
                ),
            )
            return
        if lifecycle_state != "pending":
            reply(
                _runtime.TELEGRAM_BOT,
                _runtime.format_skip_ack(
                    "Combination is not pending or active", execution_id, global_id, detail="Execution continuing"
                ),
            )
            return
        if not _runtime.mark_feature_process_runtime_skip(skip_state, global_id):
            reply(
                _runtime.TELEGRAM_BOT, _runtime.format_skip_ack("Unable to mark pending skip", execution_id, global_id)
            )
            return
        _runtime.RUNTIME_COMBINATION_REGISTRY.update_state(
            execution_id, global_id, _runtime.REGISTRY_SKIPPED, last_event="telegram_skip_requested"
        )
        reply(
            _runtime.TELEGRAM_BOT, _runtime.format_skip_ack("Removed from pending execution", execution_id, global_id)
        )
    except ValueError as error:
        reply(_runtime.TELEGRAM_BOT, _runtime.format_skip_ack("Invalid command", execution_id, detail=str(error)))


def drain_feature_process_runtime_skip_messages(
    execution_id,
    skip_state,
    active_cancel_global_ids,
    *,
    _runtime: RuntimeRecoveryRuntime,
):
    """Drain validated inbound Telegram messages into pending skip flags."""

    if _runtime.TELEGRAM_BOT is None:
        return
    for message in _runtime.TELEGRAM_BOT.drain_inbound_messages():
        _runtime.handle_feature_process_runtime_skip_message(
            message, execution_id, skip_state, active_cancel_global_ids
        )
