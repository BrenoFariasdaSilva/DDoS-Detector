"""Nonblocking samples from the fitting process, not the coordinator watcher."""

import os
import time

import psutil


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

    def __init__(self):
        self.pid = os.getpid()
        self.process = _read(lambda: psutil.Process(self.pid))
        self.previous_time = time.monotonic()
        self.previous_cpu = _read(lambda: _process_cpu(self.process))
        self.previous_host = _read(_host_cpu)

    def sample(self):
        if os.getpid() != self.pid:
            return {}  # Never report the parent from a forked scope.
        now = time.monotonic()
        cpu = _read(lambda: _process_cpu(self.process))
        host = _read(_host_cpu)
        memory = _read(lambda: self.process.memory_info())
        system = _read(psutil.virtual_memory)
        result = {
            'worker_pid': self.pid,
            'worker_cpu_percent': None,
            'system_cpu_percent': None,
            'worker_rss_bytes': memory.rss if memory is not None else None,
            'system_total_memory_bytes': system.total if system is not None else None,
            'system_available_memory_bytes': system.available if system is not None else None,
            'system_memory_percent': system.percent if system is not None else None,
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
        return result


def worker_instant_snapshot():
    """Used in queue events without an interval; CPU explicitly unavailable."""
    snapshot = WorkerResourceSampler().sample()
    snapshot['worker_cpu_percent'] = None
    snapshot['system_cpu_percent'] = None
    return snapshot
