"""Read best-effort platform counters without identifying the host or changing global CPU baselines."""

from __future__ import annotations

from importlib import import_module
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

try:
    psutil: Any = import_module("psutil")
except ModuleNotFoundError:
    psutil = None

Record = dict[str, Any]
MIB = 1024**2


def read(probe: Callable[[], Any]) -> Any:
    """Return unavailable for missing counters and processes racing with enumeration."""
    try:
        return probe()
    except Exception:
        # Only system probes run here. Treat denied, unsupported and transient failures identically.
        return None


def percent(cpu_ns: int, elapsed_ns: int) -> float | None:
    """Use 100 percent per busy logical core without clamping parallel work."""
    return 100 * cpu_ns / elapsed_ns if elapsed_ns > 0 else None


def high_water() -> float | None:
    """Read lifetime maximum RSS only on systems with known ru_maxrss units."""
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (MIB if sys.platform == "darwin" else 1024)


def free_bytes(destination: Path) -> int | None:
    """Inspect the closest existing ancestor without creating output directories."""
    for path in (destination, *destination.parents):
        if path.exists():
            return shutil.disk_usage(path).free
    return None


def system_times() -> tuple[float, float]:
    """Exclude duplicated Linux guest time and treat I/O wait as idle."""
    values = psutil.cpu_times()._asdict()
    total = sum(value for key, value in values.items() if key not in ("guest", "guest_nice"))
    return total, values["idle"] + values.get("iowait", 0)


class Sampler:
    """Keep online aggregates and collect detailed samples only on request."""

    def __init__(self, settings: Record, output: Path) -> None:
        self.settings = settings
        self.output = output
        self.process = read(lambda: psutil.Process())
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="ablation-resources", daemon=True)
        self.summary: Record = {"sample_count": 0, "sampling_interval_seconds": settings["sampling_interval_seconds"]}
        self.samples: list[Record] = []
        self.start_ns = self.previous_ns = time.perf_counter_ns()
        self.start_cpu = self.previous_cpu = time.process_time_ns()
        self.system: tuple[float, float] | None = None
        self.rss_count = 0
        self.rss_sum = 0.0

    def _disk(self) -> tuple[int | None, int | None]:
        return read(lambda: free_bytes(self.output)), read(lambda: self.process.io_counters().read_bytes)

    def start(self) -> None:
        """Capture starting counters before launching an interruptible worker."""
        if self.settings["monitor_disk"]:
            self.summary["free_before_bytes"], self.read_start = self._disk()
        if self.settings["monitor_cpu"]:
            self.times = read(lambda: self.process.cpu_times())
            if self.settings["include_system_context"]:
                self.system = read(system_times)
                self.summary.update(
                    logical_cpus=read(lambda: psutil.cpu_count()), physical_cpus=read(lambda: psutil.cpu_count(False))
                )
        self._safe_sample()
        try:
            self.thread.start()
        except RuntimeError:
            self.summary["sampler_unavailable"] = True

    def _run(self) -> None:
        while not self.stop.wait(self.settings["sampling_interval_seconds"]):
            self._safe_sample()

    def _safe_sample(self) -> None:
        try:
            self.sample()
        except Exception:
            # Diagnostics must never replace an analysis failure or expose system error text.
            self.summary["sample_errors"] = self.summary.get("sample_errors", 0) + 1

    def _extreme(self, key: str, value: float | None, *, minimum: bool = False) -> None:
        old = self.summary.setdefault(key, None)
        if value is not None:
            self.summary[key] = value if old is None else (min if minimum else max)(old, value)

    def sample(self) -> None:
        """Sample process RSS separately from the non-deduplicated process tree."""
        now = time.perf_counter_ns()
        row: Record = {}
        if self.settings["monitor_execution_time"]:
            row["elapsed_s"] = (now - self.start_ns) / 1e9
        if self.settings["monitor_cpu"]:
            cpu = time.process_time_ns()
            if self.summary["sample_count"]:
                row["process_cpu_percent"] = percent(cpu - self.previous_cpu, now - self.previous_ns)
                self._extreme("peak_process_cpu_percent", row["process_cpu_percent"])
            self.previous_cpu = cpu
        self.previous_ns = now
        if self.settings["monitor_memory"]:
            rss = row["rss_mib"] = read(lambda: self.process.memory_info().rss / MIB)
            self.summary.setdefault("initial_rss_mib", rss)
            self.summary["final_rss_mib"] = rss
            self._extreme("peak_sampled_rss_mib", rss)
            if rss is not None:
                self.rss_count += 1
                self.rss_sum += rss
            if self.settings["monitor_process_tree"]:
                children = read(lambda: self.process.children(recursive=True))
                total = None
                if children is not None and rss is not None:
                    total = read(lambda: rss + sum(child.memory_info().rss for child in children) / MIB)
                row["tree_rss_mib"] = total
                self._extreme("peak_tree_rss_mib", total)
                if total is None:
                    self.summary["incomplete_tree"] = True
            if self.settings["include_system_context"]:
                available = row["available_mib"] = read(lambda: psutil.virtual_memory().available / MIB)
                self.summary["available_mib"] = available
                self._extreme("minimum_available_mib", available, minimum=True)
                row["system_swap_used_mib"] = self.summary["system_swap_used_mib"] = read(
                    lambda: psutil.swap_memory().used / MIB
                )
        self.summary["sample_count"] += 1
        if self.settings.get("export_samples") or self.settings.get("generate_plots"):
            self.samples.append(row)

    def finish(self) -> None:
        """Join before reading terminal counters, even on interrupted analyses."""
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join()
        self._safe_sample()
        result = self.summary
        wall = time.perf_counter_ns() - self.start_ns
        if self.settings["monitor_execution_time"]:
            result["wall_s"] = wall / 1e9
        if self.settings["monitor_cpu"]:
            cpu = time.process_time_ns() - self.start_cpu
            result.update(
                cpu_s=cpu / 1e9,
                average_process_cpu_percent=percent(cpu, wall),
                effective_cores=cpu / wall if wall > 0 else None,
            )
            end = read(lambda: self.process.cpu_times())
            for field in ("user", "system"):
                result[field + "_cpu_s"] = read(lambda: getattr(end, field) - getattr(self.times, field))
            if self.settings["include_system_context"]:
                result["system_cpu_percent"] = None
                if self.system and (current := read(system_times)):
                    total, idle = (b - a for a, b in zip(self.system, current, strict=True))
                    if 0 <= idle <= total and total:
                        result["system_cpu_percent"] = 100 * (1 - idle / total)
        if self.settings["monitor_memory"]:
            result["average_rss_mib"] = self.rss_sum / self.rss_count if self.rss_count else None
            result["lifetime_high_water_mib"] = read(high_water)
        if self.settings["monitor_disk"]:
            result["free_after_bytes"], end_bytes = self._disk()
            result["process_read_bytes"] = (
                end_bytes - self.read_start
                if end_bytes is not None and self.read_start is not None and end_bytes >= self.read_start
                else None
            )
