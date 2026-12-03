"""Read native historical hardware descriptions and structured metadata."""

import re
from Dashboards.analytics import finite_number
from Dashboards.research.structured import payload


def normalize_hardware(value):
    """Normalize capacity measurements; never infer utilization."""
    parsed = payload(value)
    if isinstance(parsed, dict):
        data = parsed
    elif isinstance(value, str):
        match = re.fullmatch(
            r"(.+?)\s*\|\s*Cores:\s*(\d+)\s*\|\s*RAM:\s*([0-9.]+)\s*GB\s*\|\s*OS:\s*(.+)",
            value.strip(),
        )
        if not match:
            return {}
        data = dict(zip(("cpu_model", "cores", "ram_gb", "os"), match.groups()))
    else:
        return {}
    cores, ram = finite_number(data.get("cores")), finite_number(data.get("ram_gb"))
    if cores is None or not cores.is_integer() or cores <= 0 or ram is None or ram <= 0:
        return {}
    if not all(
        isinstance(data.get(key), str) and data[key].strip()
        for key in ("cpu_model", "os")
    ):
        return {}
    return {
        "cpu_model": data["cpu_model"].strip(),
        "cores": int(cores),
        "ram_gb": ram,
        "os": data["os"].strip(),
    }
