"""Nonblocking samples from the fitting process, not the coordinator watcher."""

import os
import time
from contextvars import ContextVar

import psutil

from utils.stacking import memory_telemetry

_ETA_SAMPLE: ContextVar[dict | None] = ContextVar("stacking_eta_sample", default=None)


def _read(fn):
    try:
        return fn()
    except (OSError, psutil.Error, AttributeError, ValueError):
        return None


def _process_cpu(process):
    times = process.cpu_times()
    return times.user + times.system


def _host_cpu():
    times = psutil.cpu_times()
    total = sum(times) - getattr(times, 'guest', 0) - getattr(times, 'guest_nice', 0)
    idle = times.idle + getattr(times, 'iowait', 0)
    return total, total - idle


class WorkerResourceSampler:
    """One scope-owned sampler; no sleeping, background sampling or global state."""

    def __init__(self, config=None):
        watcher = config.get("memory_watcher") if isinstance(config, dict) else None
        self.threshold = watcher.get("system_memory_threshold_percent", 90) if isinstance(watcher, dict) else 90
        self.latest = None
        self.pid = os.getpid()
        self.process = _read(lambda: psutil.Process(self.pid))
        self.started = _read(lambda: self.process.create_time())
        self.previous_time = time.monotonic()
        self.previous_cpu = _read(lambda: _process_cpu(self.process))
        self.previous_host = _read(_host_cpu)

    def sample(self):
        if os.getpid() != self.pid:
            return {}  # Never report the parent from a forked scope.
        now = time.monotonic()
        cpu = _read(lambda: _process_cpu(self.process))
        host = _read(_host_cpu)
        memory = memory_telemetry.sample_process(
            self.pid, expected_start=self.started, threshold_percent=self.threshold
        )
        result = {
            'worker_pid': self.pid,
            'worker_cpu_percent': None,
            'system_cpu_percent': None,
            'worker_rss_bytes': memory["rss_bytes"],
            'system_total_memory_bytes': memory["host_total_bytes"],
            'system_available_memory_bytes': memory["host_available_bytes"],
            'system_memory_percent': memory["host_percent"],
            'memory': memory,
        }
        elapsed = now - self.previous_time
        if cpu is not None and self.previous_cpu is not None and elapsed >= 0.05 and cpu >= self.previous_cpu:
            result['worker_cpu_percent'] = 100 * (cpu - self.previous_cpu) / elapsed
        if host is not None and self.previous_host is not None:
            total = host[0] - self.previous_host[0]
            busy = host[1] - self.previous_host[1]
            if total > 0 and 0 <= busy <= total:
                result['system_cpu_percent'] = 100 * busy / total
        self.previous_time, self.previous_cpu, self.previous_host = now, cpu, host
        self.latest = result
        return result

    def with_eta_sample(self, callback):
        """Share exactly the just-emitted progress sample with its synchronous ETA callback."""
        if callback is None:
            return None

        def relay(label, seconds):
            token = _ETA_SAMPLE.set(self.latest)
            try:
                return callback(label, seconds)
            finally:
                _ETA_SAMPLE.reset(token)

        return relay


def worker_instant_snapshot():
    """Reuse the current ETA interval. Other instantaneous events have no CPU interval."""
    existing = _ETA_SAMPLE.get()
    if existing and existing.get("worker_pid") == os.getpid():
        return dict(existing)
    snapshot = WorkerResourceSampler().sample()
    snapshot['worker_cpu_percent'] = None
    snapshot['system_cpu_percent'] = None
    return snapshot
