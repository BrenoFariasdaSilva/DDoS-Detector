"""Conservative CPU budget for isolated WGAN-GP benchmarks, not an OS thread cap."""

import os
from pathlib import Path


def available_cpu_budget():
    limits = [os.cpu_count() or 1]
    if hasattr(os, 'sched_getaffinity'):
        limits.append(len(os.sched_getaffinity(0)))
    # Consider the current cgroup and ancestors, including common container roots.
    root = Path('/sys/fs/cgroup')
    paths = {root}
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            _, controllers, relative = line.split(':', 2)
            if not controllers or 'cpu' in controllers.split(','):
                base = root if not controllers else root / 'cpu'
                path = base / relative.lstrip('/')
                paths.update([path, *[p for p in path.parents if p == base or base in p.parents]])
        paths.update([root / 'cpu', root / 'cpu,cpuacct'])
    except (OSError, ValueError):
        pass
    for path in paths:
        try:
            quota, period = (path / 'cpu.max').read_text().split()
            if quota != 'max':
                limits.append(max(1, int(quota) // int(period)))
        except (OSError, ValueError, ZeroDivisionError):
            pass
        try:
            quota_us = int((path / 'cpu.cfs_quota_us').read_text())
            period_us = int((path / 'cpu.cfs_period_us').read_text())
            if quota_us > 0:
                limits.append(max(1, quota_us // period_us))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1, min(limits))


def bounded_cpu_budget(requested=2):
    if not isinstance(requested, int) or isinstance(requested, bool) or requested < 1:
        raise ValueError('WGAN-GP benchmark CPU budget must be a positive integer')
    return min(requested, available_cpu_budget())
