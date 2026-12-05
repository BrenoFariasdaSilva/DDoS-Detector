"""Read native memory-watcher samples and recorded phase events, not inferred states."""

from typing import Any

import json

import pandas as pd

from Dashboards.readers import ArtifactError
from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number

SAMPLE_METRICS = (
    "target_cpu_percent",
    "target_rss_bytes",
    "target_vms_bytes",
    "target_uss_bytes",
    "target_swap_bytes",
    "system_memory_used_percent",
    "system_swap_used_percent",
    "system_available_memory_bytes",
    "target_thread_count",
    "recursive_child_process_count",
)


def watcher_analyses(content, filename):
    """Parse complete JSONL snapshot; reject malformed events and cap records."""
    if filename == "gpu_samples.jsonl":
        from Dashboards.research.gpu import gpu_analyses

        return gpu_analyses(content)
    rows: list[Any] = []
    for line in content.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        if len(rows) >= 100000:
            raise ArtifactError("Watcher exceeds 100,000-record analytical budget")
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ArtifactError("Invalid watcher record")
        metadata = record.get("phase_metadata") or {}
        if not isinstance(metadata, dict):
            raise ArtifactError("Invalid phase metadata")
        timestamp = pd.to_datetime(record.get("timestamp", ""), utc=True, errors="coerce")
        if pd.isna(timestamp):
            raise ArtifactError("Invalid watcher timestamp")
        row = {
            "timestamp": timestamp,
            **{
                key: metadata.get(key)
                for key in (
                    "run_id",
                    "event_id",
                    "phase",
                    "event_outcome",
                    "classifier_name",
                    "feature_set_name",
                    "experiment_run",
                    "dataset_source",
                    "execution_mode",
                )
            },
        }
        if filename == "memory_samples.jsonl":
            row.update(
                {
                    "target_pid": record.get("target_pid"),
                    "target_create_time": record.get("target_create_time"),
                    "sampling_error": record.get("sampling_error"),
                }
            )
            for key in SAMPLE_METRICS:
                value = metric_number(key, record.get(key))
                if value is not None and (
                    value < 0 or (key.startswith("system_") and key.endswith("percent") and value > 100)
                ):
                    value = None
                row[key] = value
        else:
            row["event_type"] = record.get("event_type")
        rows.append(row)
    if not rows:
        return []
    frame = pd.DataFrame(rows).sort_values("timestamp", kind="stable")
    if filename == "phase_events.jsonl":
        native = frame[frame.event_type == "phase_event"]
        return [
            Analysis(
                "Recorded producer phase timeline",
                native,
                "timestamp",
                "phase",
                "scatter",
                "event_outcome",
                "These are historical phase events; a start is not proof of a currently running process, and metrics"
                " completion is not cache persistence.",
            ),
            Analysis("All recorded watcher events", frame),
        ]
    output = [Analysis("Recorded resource samples", frame)]
    for key in SAMPLE_METRICS:
        valid = frame.dropna(subset=[key])
        if not valid.empty:
            output.append(
                Analysis(
                    f"Watcher — {key}",
                    valid,
                    "timestamp",
                    key,
                    "scatter",
                    note=(
                        "Main target process samples; CPU can exceed 100% on multicore systems. RSS is not total unique"
                        " process-tree memory."
                    ),
                )
            )
    return output
