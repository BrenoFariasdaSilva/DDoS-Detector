"""Resource reporting for stacking and WGAN-GP without sampling on import.

The two public formats deliberately remain distinct: worker/process-tree RSS
and per-process/GPU telemetry are different measurement contracts.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from typing import Any


def read_system_ram_percent(psutil: Any) -> float:
    """Read the current system RAM percentage."""
    return float(psutil.virtual_memory().percent)


def read_latest_snapshot(run_dir: Any) -> Any:
    """Read the last nonempty JSONL record, without acquiring a new sample."""
    if not run_dir:
        return {}
    path = os.path.join(str(run_dir), "memory_samples.jsonl")
    latest = ""
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                latest = line
    return json.loads(latest) if latest else {}


def format_percent(value: Any) -> str:
    """Format a finite metric to one decimal place."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "unavailable"
    if not math.isfinite(numeric):
        return "unavailable"
    return f"{numeric:.1f}%"


def format_gib(value: Any) -> str:
    """Format a finite, nonnegative byte value in GiB."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "unavailable"
    if not math.isfinite(numeric) or numeric < 0:
        return "unavailable"
    return f"{numeric / (1024 ** 3):.1f} GiB"


def format_gib_number(value: Any, formatter: Callable[..., str]) -> str:
    """Strip the unit from a formatted byte value."""
    label = formatter(value)
    return label.replace(" GiB", "") if label != "unavailable" else label


def first_resource_value(snapshot: dict, *keys: str) -> Any:
    """Find the first non-None metric in the supplied snapshot."""
    for key in keys:
        if isinstance(snapshot, dict) and snapshot.get(key) is not None:
            return snapshot.get(key)
    return None


def wgangp_suffix(memory: Any, cpu_percent: Any, process_rss: int | None,
                  devices: list[tuple], process_cpu_percent: float | None = None) -> str:
    """Format the WGAN-GP host/process/GPU telemetry contract."""
    if memory is None:
        ram_label = "N/A"
    else:
        used = (memory.total - memory.available) / (1024 ** 3)
        total = memory.total / (1024 ** 3)
        ram_label = f"{used:.1f}/{total:.1f} GiB ({memory.percent:.1f}%)"
    process_label = f"{process_rss / (1024 ** 3):.2f} GiB" if process_rss is not None else "N/A"
    cpu_label = f"{float(cpu_percent):.1f}%" if cpu_percent is not None else "N/A"
    process_cpu_label = f"{float(process_cpu_percent):.1f}%" if process_cpu_percent is not None else "N/A"
    if devices:
        gpu_label = ", ".join(f"GPU {index}: {utilization}%" for index, utilization, _, _ in devices)
        vram_label = ", ".join(
            f"GPU {index}: {used}/{total} MiB ({100 * used / total:.1f}%)"
            for index, _, used, total in devices
        )
    else:
        gpu_label, vram_label = "N/A", "N/A"
    return (f" | System RAM: {ram_label} | Process RAM: {process_label} | CPU: {cpu_label}"
            f" | Process CPU: {process_cpu_label} | GPU Usage: {gpu_label} | GPU VRAM: {vram_label}")


def stacking_suffix(snapshot: dict | None, allow_worker_cpu: bool, *,
                    resolve: Callable[..., Any], percent: Callable[..., str],
                    gib: Callable[..., str], gib_number: Callable[..., str]) -> str:
    """Format worker and system metrics using existing field aliases and units."""
    resource = snapshot if isinstance(snapshot, dict) else {}
    worker_cpu = resolve(resource, "worker_cpu_percent", "process_tree_cpu_percent", "target_cpu_percent") \
        if allow_worker_cpu else None
    system_cpu = resolve(resource, "system_cpu_percent", "system_cpu_used_percent", "host_cpu_percent")
    worker_ram = resolve(resource, "worker_rss_bytes", "process_tree_rss_bytes",
                         "recursive_child_process_nondedup_rss_bytes", "target_rss_bytes")
    total = resolve(resource, "system_total_memory_bytes", "system_memory_total_bytes", "total_memory_bytes")
    used = resolve(resource, "system_used_memory_bytes", "system_memory_used_bytes", "used_memory_bytes")
    available = resolve(resource, "system_available_memory_bytes", "system_memory_available_bytes",
                        "available_memory_bytes")
    if used is None and total is not None and available is not None:
        used = max(0, float(total) - float(available))
    ram_percent = resolve(resource, "system_memory_percent", "system_memory_used_percent", "system_ram_percent")
    used_label, total_label, percent_label = gib_number(used), gib_number(total), percent(ram_percent)
    ram = ("unavailable" if "unavailable" in (used_label, total_label, percent_label)
           else f"{used_label}/{total_label} GiB ({percent_label})")
    return (f" | Worker CPU: {percent(worker_cpu)} | System CPU: {percent(system_cpu)}"
            f" | Worker RAM: {gib(worker_ram)} | System RAM: {ram}"
            " | Worker CPU Unit: one logical CPU | Worker RAM Unit: RSS")
