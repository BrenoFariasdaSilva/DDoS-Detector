"""Shared dataset naming and hardware reporting for experiment metadata."""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Any


def get_dataset_name(input_path: str) -> str:
    """Return the first component following /Datasets/, or the basename."""
    datasets_pos = input_path.find("/Datasets/")
    if datasets_pos != -1:
        after_datasets = input_path[datasets_pos + len("/Datasets/"):]
        next_slash = after_datasets.find("/")
        if next_slash != -1:
            return after_datasets[:next_slash]
        return after_datasets.split("/")[0] if "/" in after_datasets else after_datasets
    return os.path.basename(input_path)


def get_hardware_specifications(
    psutil: Any, platform: Any = platform, subprocess: Any = subprocess,
    *, optional_psutil: bool = False,
) -> dict[str, Any]:
    """Collect the historical CPU, physical-core, RAM and OS metadata."""
    system = platform.system()
    try:
        if system == "Windows":
            out = subprocess.check_output("wmic cpu get Name", shell=True).decode(
                errors="ignore"
            )
            cpu_model = out.strip().split("\n")[1].strip()
        elif system == "Linux":
            cpu_model = "Unknown"
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if "model name" in line:
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        elif system == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"])
            cpu_model = out.decode().strip()
        else:
            cpu_model = "Unknown"
    except Exception:
        cpu_model = "Unknown"
    cores = psutil.cpu_count(logical=False) if not optional_psutil or psutil else None
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1) if not optional_psutil or psutil else None
    os_name = f"{platform.system()} {platform.release()}"
    return {"cpu_model": cpu_model, "cores": cores, "ram_gb": ram_gb, "os": os_name}


def format_hardware(specifications: dict[str, Any]) -> str:
    """Format host capacity using the established stacking CSV convention."""
    return (
        f"{specifications['cpu_model']} | Cores: {specifications['cores']}"
        f" | RAM: {specifications['ram_gb']} GB | OS: {specifications['os']}"
    )


def current_hardware(specifications_provider=None) -> str | None:
    """Capture the current host, returning no evidence if detection fails.

    An injectable provider keeps entry-point compatibility and permits tests
    without probing the machine. Never use this to backfill historical rows.
    """
    try:
        if specifications_provider is None:
            import psutil

            return format_hardware(get_hardware_specifications(psutil))
        return format_hardware(specifications_provider())
    except Exception:
        return None


def annotate_hardware(frame: Any, *, column: str = "Hardware",
                      specifications_provider=None) -> Any:
    """Annotate a newly produced table without changing its scientific data.

    An existing column (including unknown historical values) is authoritative.
    New columns are placed immediately after elapsed_time_s when available.
    The input is not mutated, including its index or column order.
    """
    if column in frame.columns:
        return frame
    output = frame.copy()
    position = (output.columns.get_loc("elapsed_time_s") + 1
                if "elapsed_time_s" in output.columns else len(output.columns))
    output.insert(position, column, current_hardware(specifications_provider))
    return output


class HardwareSchemaError(ValueError):
    """An ambiguous hardware schema must not be silently overwritten."""


def result_hardware_header(
    columns: list[str], preferred: str = "Hardware",
) -> tuple[list[str], str]:
    """Retain the native schema or add its missing hardware field.

    Reject ambiguous duplicate aliases rather than silently losing provenance.
    The configured list is never mutated.
    """
    header = list(columns)
    aliases = [column for column in header if column.casefold() == "hardware"]
    if len(aliases) > 1:
        raise HardwareSchemaError("Result header has multiple hardware columns")
    if aliases:
        return header, aliases[0]
    position = (header.index("elapsed_time_s") + 1
                if "elapsed_time_s" in header else len(header))
    header.insert(position, preferred)
    return header, preferred


def align_hardware_column(frame: Any, column: str) -> Any:
    """Match historical hardware capitalization to the configured result header."""
    aliases = [name for name in frame.columns
               if isinstance(name, str) and name.casefold() == "hardware"]
    if len(aliases) > 1:
        raise HardwareSchemaError("Result data has multiple hardware columns")
    if aliases and aliases[0] != column:
        return frame.rename(columns={aliases[0]: column})
    return frame
