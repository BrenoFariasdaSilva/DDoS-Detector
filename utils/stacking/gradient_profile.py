"""Opt-in diagnostics for a single unchanged sklearn GradientBoosting fit.

No estimator monkeypatches, training-data copies or cache writes. The detailed
profiler is diagnostic only; benchmark normal fits without it.
"""

from typing import Any

import cProfile
import datetime
import json
import os
from pathlib import Path
import pstats

from types import ModuleType

try:
    import resource as _resource

    resource: ModuleType | None = _resource
except ImportError:  # Windows has no POSIX getrusage.
    resource = None
import tempfile
import time
import uuid

import numpy as np
import psutil
import sklearn
from threadpoolctl import threadpool_info


def _safe(fn):
    try:
        return fn()
    except Exception:
        return None


def resource_snapshot(full=False):
    process = psutil.Process()
    usage = _safe(lambda: resource.getrusage(resource.RUSAGE_SELF)) if resource is not None else None
    cpu = _safe(process.cpu_times)
    out = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "rss_bytes": _safe(lambda: process.memory_info().rss),
        "available_bytes": _safe(lambda: psutil.virtual_memory().available),
        "cpu_seconds": (
            usage.ru_utime + usage.ru_stime
            if usage is not None
            else (cpu.user + cpu.system if cpu is not None else None)
        ),
        "major_faults": usage.ru_majflt if usage is not None else None,
        "minor_faults": usage.ru_minflt if usage is not None else None,
        "peak_rss_native_units": usage.ru_maxrss if usage is not None else None,
        "swap": _safe(lambda: psutil.swap_memory()._asdict()),
        "disk_io": _safe(lambda: getattr(psutil.disk_io_counters(), "_asdict")()),
        "process_io": _safe(lambda: getattr(process, "io_counters")()._asdict()),
    }
    if full:
        out.update(
            memory_full=_safe(lambda: process.memory_full_info()._asdict()),
            affinity=_safe(lambda: getattr(process, "cpu_affinity")()),
            threadpools=_safe(threadpool_info),
            cgroup_memory_max=_safe(lambda: Path('/sys/fs/cgroup/memory.max').read_text().strip()),
            cgroup_memory_current=_safe(lambda: Path('/sys/fs/cgroup/memory.current').read_text().strip()),
            cgroup_cpu_max=_safe(lambda: Path('/sys/fs/cgroup/cpu.max').read_text().strip()),
        )
    return out


def _class_counts(y):
    # Chunked diagnostics; avoid sorting/copying a complete large label vector.
    result: dict[Any, Any] = {}
    for start in range(0, len(y), 100_000):
        block = y.iloc[start : start + 100_000] if hasattr(y, 'iloc') else y[start : start + 100_000]
        values, counts = np.unique(np.asarray(block), return_counts=True)
        for value, count in zip(values, counts):
            key = repr(value.item() if hasattr(value, 'item') else value)
            result[key] = result.get(key, 0) + int(count)
    return result


def _profile_rows(profiler):
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    return [
        {
            "function": str(key),
            "calls": getattr(stats, "stats")[key][1],
            "self_seconds": getattr(stats, "stats")[key][2],
            "cumulative_seconds": getattr(stats, "stats")[key][3],
        }
        for key in getattr(stats, "fcn_list")[:60]
    ]


def _publish(directory, record):
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'gb-fit-{os.getpid()}-{uuid.uuid4().hex}.json'
    fd, temporary = tempfile.mkstemp(prefix='.gb-fit-', dir=directory)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(record, stream, default=repr, indent=2, allow_nan=False)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def fit_gradient_profiled(model, X, y, options, directory=None, detailed=False, context=None):
    """Run one public fit, preserving callback results/exceptions and inputs."""
    if not directory:
        return model.fit(X, y, **options)
    started = time.perf_counter()
    record = {
        "context": context or {},
        "pid": os.getpid(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "psutil": psutil.__version__,
        "params": model.get_params(deep=False),
        "shape": list(X.shape) if hasattr(X, 'shape') else None,
        "dtype": str(getattr(X, 'dtype', getattr(X, 'dtypes', None))),
        "input_type": type(X).__name__,
        "strides": getattr(X, 'strides', None),
        "class_counts": _safe(lambda: _class_counts(y)),
        "start": _safe(lambda: resource_snapshot(full=True)),
        "stages": [],
        "detailed_profiler_enabled": bool(detailed),
    }
    profiler = cProfile.Profile() if detailed else None
    fit_options = dict(options)
    original_monitor = fit_options.get('monitor')
    previous = time.perf_counter()
    fit_start = previous
    record['diagnostic_setup_seconds'] = fit_start - started

    def monitor(index, estimator, local_variables):
        nonlocal previous
        now = time.perf_counter()
        stage = {
            "completed_stage": int(index) + 1,
            "seconds_since_previous_monitor": now - previous,
            "seconds_since_fit_start": now - fit_start,
        }
        record['stages'].append(stage)
        callback_start = time.perf_counter()
        try:
            return original_monitor(index, estimator, local_variables) if original_monitor is not None else False
        finally:
            stage['callback_seconds'] = time.perf_counter() - callback_start
            previous = time.perf_counter()

    fit_options['monitor'] = monitor
    try:
        if profiler is not None:
            profiler.enable()
        result = model.fit(X, y, **fit_options)
        record['outcome'] = 'completed'
        record['fitted_stages'] = getattr(model, 'n_estimators_', None)
        return result
    except BaseException as exc:
        record['outcome'] = type(exc).__name__
        raise
    finally:
        fit_end = time.perf_counter()
        if profiler is not None:
            profiler.disable()
        record['fit_seconds_including_callbacks'] = fit_end - fit_start
        record['post_last_monitor_seconds'] = fit_end - previous
        record['end'] = _safe(lambda: resource_snapshot(full=True))
        if profiler is not None:
            record['cprofile_top_cumulative'] = _safe(lambda: _profile_rows(profiler))
        try:
            _publish(directory, record)
        except Exception as exc:
            # Diagnostics must not replace the original exception or model result.
            import warnings

            try:
                warnings.warn(f'Gradient Boosting profile publication failed: {exc}', RuntimeWarning)
            except Exception:
                pass
