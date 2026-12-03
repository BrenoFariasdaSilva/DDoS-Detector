"""Visualize recorded NVIDIA device observations without process attribution."""

import json
import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number


def gpu_analyses(content):
    rows = []
    identities = set()
    for line in content.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        if len(rows) >= 100000:
            raise ValueError("GPU sample budget exceeded")
        raw = json.loads(line)
        if (
            not isinstance(raw, dict)
            or raw.get("schema_version") != 1
            or raw.get("scope") != "device_wide"
            or not isinstance(raw.get("device_uuid"), str)
            or not raw["device_uuid"]
        ):
            raise ValueError("Invalid GPU sample schema")
        stamp = pd.to_datetime(raw.get("timestamp"), utc=True, errors="coerce")
        if pd.isna(stamp) or (raw["device_uuid"], stamp) in identities:
            raise ValueError("Invalid or duplicate GPU timestamp")
        identities.add((raw["device_uuid"], stamp))
        row = {"timestamp": stamp, "device_uuid": raw["device_uuid"]}
        for metric in (
            "gpu_utilization_percent",
            "memory_used_mib",
            "memory_total_mib",
            "power_w",
        ):
            value = metric_number(metric, raw.get(metric))
            row[metric] = (
                value
                if value is not None
                and value >= 0
                and (metric != "gpu_utilization_percent" or value <= 100)
                else None
            )
        used, total = row["memory_used_mib"], row["memory_total_mib"]
        row["device_memory_fraction"] = (
            used / total
            if used is not None
            and total is not None
            and 0 <= used <= total
            and total > 0
            else None
        )
        rows.append(row)
    if not rows:
        return []
    frame = pd.DataFrame(rows).sort_values("timestamp")
    note = "Device-wide NVIDIA observations, not target-process utilization, training energy or isolated GPU efficiency. Other processes may contribute."
    return [Analysis("Recorded NVIDIA device samples", frame, note=note)] + [
        Analysis(
            f"NVIDIA device — {metric}",
            frame.dropna(subset=[metric]),
            "timestamp",
            metric,
            "scatter",
            "device_uuid",
            note,
        )
        for metric in (
            "gpu_utilization_percent",
            "memory_used_mib",
            "device_memory_fraction",
            "power_w",
        )
        if frame[metric].notna().any()
    ]
