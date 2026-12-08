"""Worker admission for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from colorama import Style
from typing import Any
from typing import Optional
from typing import Tuple
import os
import sys


def resolve_dynamic_feature_capacity_limit(capacity_control: dict, *, psutil: Any) -> dict:
    """Recalculate safe worker admission from current RAM."""

    memory_snapshot = psutil.virtual_memory()
    safe_available_bytes = max(
        0, int(getattr(memory_snapshot, "available", 0)) - int(capacity_control["reserve_bytes"])
    )
    largest_worker_bytes = max(0, int(capacity_control["largest_worker_bytes"]))
    pending_worker_count = max(1, int(capacity_control["pending_worker_count"]))
    admitted_worker_count = (
        pending_worker_count
        if largest_worker_bytes == 0
        else max(1, min(pending_worker_count, safe_available_bytes // largest_worker_bytes))
    )
    hard_worker_cap = capacity_control.get("hard_worker_cap")
    if hard_worker_cap is not None:
        admitted_worker_count = min(admitted_worker_count, int(hard_worker_cap))
    return {
        "admitted_worker_count": int(admitted_worker_count),
        "safe_available_bytes": safe_available_bytes,
        "available_bytes": int(getattr(memory_snapshot, "available", 0)),
    }


def acquire_dynamic_feature_capacity(
    capacity_control: dict,
    feature_set: str,
    worker_index: int,
    phase_ratio: Any,
    *,
    resolve_dynamic_feature_capacity_limit: Callable[..., Any],
) -> None:
    """Wait until current RAM permits another matrix-heavy worker."""

    with capacity_control["condition"]:
        while True:
            capacity_limit = resolve_dynamic_feature_capacity_limit(capacity_control)
            active_workers = int(capacity_control["active_workers"].value)
            if active_workers < int(capacity_limit["admitted_worker_count"]):
                capacity_control["active_workers"].value = active_workers + 1
                print(
                    f"[RESOURCE CAPACITY] Feature Set={feature_set} | Worker Index={worker_index} | PID={os.getpid()} |"
                    f" State=Admitted | Ratio={phase_ratio} | Active"
                    f" Workers={active_workers + 1}/{capacity_limit['admitted_worker_count']} | Safe Available"
                    f" Bytes={capacity_limit['safe_available_bytes']} | Available"
                    f" Bytes={capacity_limit['available_bytes']}"
                )
                sys.stdout.flush()
                return
            print(
                f"[RESOURCE CAPACITY] Feature Set={feature_set} | Worker Index={worker_index} | PID={os.getpid()} |"
                f" State=Waiting | Ratio={phase_ratio} | Active"
                f" Workers={active_workers}/{capacity_limit['admitted_worker_count']} | Safe Available"
                f" Bytes={capacity_limit['safe_available_bytes']} | Available Bytes={capacity_limit['available_bytes']}"
            )
            sys.stdout.flush()
            capacity_control["condition"].wait(timeout=30.0)


def set_threads_limit_based_on_ram(
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    TELEGRAM_BOT: Any,
    psutil: Any,
    send_exception_via_telegram: Any,
    send_telegram_message: Any,
    verbose_output: Callable[..., Any],
):
    """
    Sets threads limit to 1 if system RAM is below threshold to avoid memory issues.

    Also enforces n_jobs=1 in config when RAM is constrained or low_memory is active,
    so all downstream model instantiation respects the safe parallelism ceiling and
    prevents OOM-induced process termination during parallel model fitting.

    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Threads limit value
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Verifying system RAM to set threads_limit...{Style.RESET_ALL}", config=config
        )  # Output the verbose message

        threads_limit = config.get("evaluation", {}).get("threads_limit", 2)  # Get threads limit from config
        ram_threshold = config.get("evaluation", {}).get("ram_threshold_gb", 32)  # Get RAM threshold from config
        ram_gb = psutil.virtual_memory().total / (1024**3)  # Get total system RAM in GB

        if ram_gb <= ram_threshold:  # If RAM is less than or equal to threshold
            threads_limit = 1  # Set threads_limit to 1
            verbose_output(
                f"{BackgroundColors.YELLOW}System RAM is {ram_gb:.1f}GB (<={ram_threshold}GB). Setting threads_limit to"
                f" 1.{Style.RESET_ALL}",
                config=config,
            )

        low_memory = config.get("execution", {}).get(
            "low_memory", False
        )  # Read low memory flag to determine if model-level parallelism must also be restricted
        current_n_jobs = config.get("evaluation", {}).get(
            "n_jobs", 1
        )  # Read the currently configured n_jobs value before any override
        effective_n_jobs = (
            1 if (threads_limit == 1 or low_memory) else current_n_jobs
        )  # Force n_jobs to 1 when RAM-constrained or low_memory is active to prevent OOM during parallel model fitting
        config.setdefault("evaluation", {})[
            "n_jobs"
            # Write effective n_jobs back into config so all downstream model instantiation respects the safe value
        ] = effective_n_jobs

        if effective_n_jobs != current_n_jobs:  # Verify if n_jobs was actually changed to issue a visible diagnostic
            reason = (
                "low_memory=True" if low_memory else f"ram_gb={ram_gb:.1f}GB (<={ram_threshold}GB)"
            )  # Determine the specific reason that triggered the n_jobs override
            print(
                f"{BackgroundColors.YELLOW}[RESOURCE GUARD] n_jobs overridden:"
                f" {BackgroundColors.CYAN}{current_n_jobs}{BackgroundColors.YELLOW} ->"
                f" {BackgroundColors.CYAN}{effective_n_jobs}{BackgroundColors.YELLOW} (reason: {reason}). Prevents OOM"
                f" during parallel model fitting.{Style.RESET_ALL}"
            )  # Inform operator that n_jobs was limited for OOM safety
            send_telegram_message(
                TELEGRAM_BOT,
                f"[RESOURCE GUARD] n_jobs overridden: {current_n_jobs} -> {effective_n_jobs} (reason: {reason})."
                " Prevents OOM during parallel model fitting.",
            )  # Notify Telegram about the resource guard activation for remote monitoring

        return threads_limit  # Return the threads limit value
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_feature_extraction_n_jobs(
    config=None, *, CONFIG: dict, psutil: Any, validate_feature_extraction_n_jobs: Callable[..., Any]
) -> Tuple[int, int, Optional[str]]:
    """
    Resolve requested and effective feature extraction thread counts.

    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: Tuple of requested value, effective value, and optional adjustment reason.
    """

    if config is None:  # Use global configuration when no explicit configuration is supplied.
        config = CONFIG  # Assign the global runtime configuration.

    requested_n_jobs = validate_feature_extraction_n_jobs(
        config.get("evaluation", {}).get("feature_extraction_n_jobs", 1)
    )  # Read and validate the independent feature extraction setting.
    available_cpus = max(1, os.cpu_count() or 1)  # Resolve a safe positive CPU availability value.
    effective_n_jobs = (
        available_cpus if requested_n_jobs == -1 else min(requested_n_jobs, available_cpus)
    )  # Resolve all-CPU mode and prevent CPU oversubscription.
    adjustment_reasons = []  # Accumulate only reasons that reduce the requested feature extraction capacity.
    if requested_n_jobs > available_cpus:  # Detect a fixed request above available CPU capacity.
        adjustment_reasons.append(
            f"requested value exceeds {available_cpus} available CPUs"
        )  # Record the CPU-capacity reduction reason.

    low_memory = bool(
        config.get("execution", {}).get("low_memory", False)
    )  # Read the existing low-memory safety setting.
    ram_threshold = float(
        config.get("evaluation", {}).get("ram_threshold_gb", 32)
    )  # Read the existing classifier RAM threshold without changing it.
    ram_gb = psutil.virtual_memory().total / (1024**3)  # Read total system RAM using the existing project mechanism.
    ram_constrained = ram_gb <= ram_threshold  # Apply the existing RAM threshold comparison to feature extraction.
    if effective_n_jobs != 1 and (
        low_memory or ram_constrained
    ):  # Force sequential feature extraction under the existing memory safety conditions.
        effective_n_jobs = 1  # Reduce PCA numerical work to one thread for RAM safety.
        adjustment_reasons.append(
            "low_memory=True" if low_memory else f"ram_gb={ram_gb:.1f}GB (<={ram_threshold:g}GB)"
        )  # Record the exact memory safety reason.

    adjustment_reason = (
        "; ".join(adjustment_reasons) if adjustment_reasons else None
    )  # Format an optional concise adjustment reason.
    return (
        requested_n_jobs,
        effective_n_jobs,
        adjustment_reason,
    )  # Return independent requested and effective feature extraction values.
