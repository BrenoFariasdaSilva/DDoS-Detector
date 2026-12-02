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
