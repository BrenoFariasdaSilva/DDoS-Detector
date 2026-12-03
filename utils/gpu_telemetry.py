"""Optional, throttled NVIDIA device-wide telemetry in the independent watcher."""

import csv
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone


FIELDS = (
    "index",
    "uuid",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "power.draw",
)


def parse_device_samples(text):
    """Parse explicit nvidia-smi readings, leaving unsupported values absent."""
    records = []
    seen = set()
    for row in csv.reader(text.splitlines()):
        if len(row) != len(FIELDS) or len(records) >= 64:
            raise ValueError("Invalid GPU query response")
        index, uuid, utilization, used, total, power = (value.strip() for value in row)
        if not index.isdigit() or not uuid or uuid in seen:
            raise ValueError("Invalid or duplicate GPU identity")
        seen.add(uuid)
        record = {"device_index": int(index), "device_uuid": uuid}
        for key, raw in (
            ("gpu_utilization_percent", utilization),
            ("memory_used_mib", used),
            ("memory_total_mib", total),
            ("power_w", power),
        ):
            try:
                value = float(raw)
            except ValueError:
                continue
            if (
                math.isfinite(value)
                and value >= 0
                and (key != "gpu_utilization_percent" or value <= 100)
            ):
                record[key] = value
        if (
            "memory_used_mib" in record
            and "memory_total_mib" in record
            and record["memory_used_mib"] > record["memory_total_mib"]
        ):
            record.pop("memory_used_mib")
        records.append(record)
    return records


class GpuSampler:
    """No CUDA context creation, no shell, and no repeated failed rapid queries."""

    def __init__(
        self, enabled, interval=30, *, clock=time.monotonic, runner=subprocess.run
    ):
        self.path = shutil.which("nvidia-smi") if enabled else None
        self.interval = max(30, interval)
        self.clock = clock
        self.runner = runner
        self.next_due = 0

    def sample(self):
        now = self.clock()
        if self.path is None or now < self.next_due:
            return []
        self.next_due = now + self.interval
        try:
            result = self.runner(
                [
                    self.path,
                    "--query-gpu=" + ",".join(FIELDS),
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=True,
                env={**os.environ, "LC_ALL": "C"},
            )
            if len(result.stdout) > 65536:
                return []
            rows = parse_device_samples(result.stdout)
            stamp = datetime.now(timezone.utc).isoformat()
            return [
                {"schema_version": 1, "timestamp": stamp, "scope": "device_wide", **row}
                for row in rows
            ]
        except (OSError, ValueError, subprocess.SubprocessError):
            return []
