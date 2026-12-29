"""Attribute inclusive execution costs without introducing scientific dependencies."""

from __future__ import annotations

from argparse import Namespace
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Iterator

from .sampling import MIB, Record, Sampler, percent, read

_ACTIVE: ContextVar[Monitor | None] = ContextVar("ablation_monitor", default=None)


class Monitor:
    """Own counters for a single analysis invocation, including retries and cache hits."""

    def __init__(self, options: Namespace) -> None:
        self.settings = options.resources
        output = options.dataset_root if options.directory == "ablation" else Path(options.directory)
        self.sampler = Sampler(self.settings, output)
        self.costs: dict[tuple[str, str | None], Record] = {}
        self.disk: Record = dict(
            output_files=0,
            output_bytes=0,
            peak_staged_bytes=0,
            reclaimed_bytes=0,
            retained_snapshot_bytes=None,
            spill_bytes=0,
        )
        self.pending: Record = {}
        self.report: Record = dict(summary=self.sampler.summary, stages=[], samples=self.sampler.samples)
        if self.settings["monitor_disk"]:
            self.report["disk"] = self.disk

    def record(self, name: str, dataset: str | None, elapsed: int, cpu: int) -> None:
        """Aggregate repeated scopes without keeping per-file samples."""
        row = self.costs.setdefault((name, dataset), dict(stage=name, dataset=dataset, calls=0))
        row["calls"] += 1
        if self.settings["monitor_execution_time"]:
            row["wall_s"] = row.get("wall_s", 0.0) + elapsed / 1e9
        if self.settings["monitor_cpu"]:
            row["cpu_s"] = row.get("cpu_s", 0.0) + cpu / 1e9
            if self.settings["monitor_execution_time"]:
                row["process_cpu_percent"] = percent(round(row["cpu_s"] * 1e9), round(row["wall_s"] * 1e9))
        if self.settings["monitor_memory"] and name not in ("hashing", "parsing"):
            rss = read(lambda: self.sampler.process.memory_info().rss / MIB)
            if rss is not None:
                row["max_end_rss_mib"] = max(rss, row.get("max_end_rss_mib", 0))

    def stamp(self, field: str) -> None:
        """Use UTC timestamps for display only."""
        if self.settings["monitor_execution_time"]:
            self.sampler.summary[field] = datetime.now(timezone.utc).isoformat()


@contextmanager
def measure(options: Namespace) -> Iterator[None]:
    """Bind telemetry to this invocation and always stop its worker."""
    options.resource_report = None
    if not options.resources["enabled"]:
        inactive = _ACTIVE.set(None)
        try:
            yield
        finally:
            _ACTIVE.reset(inactive)
        return
    monitor = Monitor(options)
    token = _ACTIVE.set(monitor)
    try:
        monitor.stamp("started_at")
        try:
            monitor.sampler.start()
        except Exception:
            monitor.sampler.summary["start_failed"] = True
        yield
    finally:
        _ACTIVE.reset(token)
        try:
            monitor.sampler.finish()
        except Exception:
            monitor.sampler.summary["finish_failed"] = True
        monitor.stamp("completed_at")
        if monitor.settings["monitor_disk"]:
            for key in ("free_before_bytes", "free_after_bytes", "process_read_bytes"):
                monitor.disk[key] = monitor.sampler.summary.pop(key, None)
        monitor.report["stages"] = list(monitor.costs.values())
        options.resource_report = monitor.report


@contextmanager
def stage(name: str, dataset: str | None = None) -> Iterator[None]:
    """Time nested work inclusively. Dataset scopes exclude shared work."""
    monitor = _ACTIVE.get()
    if monitor is None:
        yield
        return
    if not monitor.settings["per_dataset"]:
        dataset = None
    if not monitor.settings["per_stage"] and (name != "dataset" or dataset is None):
        yield
        return
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    try:
        yield
    finally:
        try:
            monitor.record(name, dataset, time.perf_counter_ns() - wall, time.process_time_ns() - cpu)
        except Exception:
            monitor.sampler.summary["stage_incomplete"] = True


def disk() -> Record | None:
    """Return the active storage counters, if requested."""
    monitor = _ACTIVE.get()
    return monitor.disk if monitor and monitor.settings["monitor_disk"] else None


def start_attempt() -> None:
    """Forget uncommitted evidence while preserving the maximum staging footprint."""
    monitor = _ACTIVE.get()
    if monitor and monitor.settings["monitor_disk"]:
        monitor.pending = dict(output_files=0, output_bytes=0)
        monitor.disk.pop("verified_bytes", None)
        monitor.disk.pop("reuse_incomplete", None)


def published() -> None:
    """Move counters into the report only after all pointers have advanced."""
    monitor = _ACTIVE.get()
    if monitor and monitor.settings["monitor_disk"]:
        monitor.disk.update(monitor.pending)
        monitor.disk["snapshots_generated"] = monitor.pending.get("staged_snapshots", 0)


def staged(folder: Path, dataset: str | None) -> None:
    """Count generated snapshot files once before their same-filesystem rename."""
    monitor = _ACTIVE.get()
    if not monitor or not monitor.settings["monitor_disk"]:
        return
    counters = monitor.pending
    counters["staged_snapshots"] = counters.get("staged_snapshots", 0) + 1
    try:
        sizes = [(p.suffix, p.stat().st_size) for p in folder.iterdir()]
    except OSError:
        counters["output_incomplete"] = True
        return
    for suffix, size in sizes:
        kind = {".png": "plots", ".svg": "plots", ".md": "markdown", ".tex": "latex"}.get(suffix, suffix[1:])
        key = kind + "_bytes"
        counters[key] = counters.get(key, 0) + size
        counters["output_bytes"] += size
        counters["output_files"] += 1
    monitor.disk["peak_staged_bytes"] = max(monitor.disk["peak_staged_bytes"], counters["output_bytes"])
    if dataset and monitor.settings["per_dataset"]:
        counters.setdefault("dataset_output_bytes", {})[dataset] = sum(size for _, size in sizes)
