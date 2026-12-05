"""Opt-in native KNN inference tuning; never change estimator/search semantics.

No query reblocking, index replacement, approximate math, or training changes.
The default is the original call. Native tuning is deliberately restricted to
large dense queries where sklearn's auto reduction stays parallel-on-X.
"""

import json
import os
from pathlib import Path
import sys
import threading
import time

import joblib
import numpy as np
import psutil
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_info, threadpool_limits

# Explicitly reviewed kernel family; new versions must be revalidated.
_SUPPORTED = {'1.7.0', '1.8.0'}
_MIB = 1024**2


def _positive(value):
    try:
        return int(value) if str(value).isdigit() and int(value) > 0 else 0
    except (TypeError, ValueError):
        return 0


def _settings(config):
    settings = (config or {}).get('stacking', {}).get('knn_performance', {})
    if not isinstance(settings, dict):
        settings = {}
    return (
        _positive(os.getenv('DDOS_KNN_NATIVE_THREADS', settings.get('native_threads', 0))),
        os.getenv('DDOS_KNN_PROFILE', '1' if settings.get('profile', False) else '0') == '1',
    )


def _resources():
    """Conservative Linux cgroup-v2 accounting, including ancestors.

    Unknown accounting means no experimental extra concurrency. joblib also
    accounts for affinity and cgroup restrictions. No task pool is created.
    """
    try:
        root = Path('/sys/fs/cgroup')
        if not (root / 'cgroup.controllers').is_file():
            return None
        relative = next(
            line.split(':', 2)[2]
            for line in Path('/proc/self/cgroup').read_text().splitlines()
            if line.startswith('0::')
        )
        leaf = root / relative.lstrip('/')
        if not leaf.is_dir():
            return None
        cpus = min(joblib.cpu_count(), len(getattr(os, "sched_getaffinity")(0)))
        available = psutil.virtual_memory().available
        for directory in (leaf, *leaf.parents):
            if directory == root.parent:
                break
            # A real host's cgroup root is unlimited and may lack these files.
            # Non-root missing accounting is not silently treated as unlimited.
            if directory == root and not (directory / 'cpu.max').exists():
                continue
            quota, period = (directory / 'cpu.max').read_text().split()
            if quota != 'max':
                cpus = min(cpus, int(quota) // int(period))
            current = int((directory / 'memory.current').read_text())
            for name in ('memory.max', 'memory.high'):
                limit = (directory / name).read_text().strip()
                if limit != 'max':
                    available = min(available, max(0, int(limit) - current))
        return cpus, available
    except (OSError, ValueError, StopIteration, AttributeError, psutil.Error):
        return None


def _plan(model, X, config, native):
    """Return a route and budget, or an explicit reason for baseline fallback."""
    if not native:
        return None, 'disabled'
    if type(model) is not KNeighborsClassifier or sklearn.__version__ not in _SUPPORTED:
        return None, 'unsupported estimator or sklearn version'
    evaluation = (config or {}).get('evaluation', {})
    workers = evaluation.get('feature_set_workers') or {}
    if (
        threading.current_thread() is not threading.main_thread()
        or evaluation.get('n_jobs', 1) != 1
        or evaluation.get('feature_extraction_n_jobs', 1) != 1
        or not isinstance(workers, dict)
        or any(workers.values())
        or getattr(model, "n_jobs") != 1
    ):
        return None, 'requires sequential single-job owner'
    if (
        type(X) not in (np.ndarray, np.memmap)
        or X.ndim != 2
        or not len(X)
        or not X.flags.c_contiguous
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or hasattr(model, 'feature_names_in_')
        or getattr(model, 'outputs_2d_', True)
        or X.shape[1] != getattr(model, 'n_features_in_', None)
        or getattr(model, "weights") not in ('uniform', 'distance')
        or getattr(model, "metric") not in ('minkowski', 'euclidean')
        or getattr(model, 'effective_metric_', None) != 'euclidean'
        or getattr(model, "n_neighbors") > getattr(model, 'n_samples_fit_', 0)
    ):
        return None, 'unsupported input or fitted state'
    fitted = getattr(model, "_fit_X")
    if type(fitted) not in (np.ndarray, np.memmap) or fitted.dtype != X.dtype or not fitted.flags.c_contiguous:
        return None, 'unsupported fitted array layout'
    route = getattr(model, "_fit_method")
    if route == 'brute' and native:
        from sklearn.metrics import _pairwise_distances_reduction

        ArgKmin = _pairwise_distances_reduction.ArgKmin
        ArgKminClassMode = getattr(_pairwise_distances_reduction, "ArgKminClassMode")
        from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

        if not (
            ArgKmin.is_usable_for(X, fitted, getattr(model, "effective_metric_"))
            and (
                getattr(model, "weights") != 'uniform'
                or ArgKminClassMode.is_usable_for(X, fitted, getattr(model, "metric"))
            )
        ):
            return None, 'non-native brute reduction'
        old_threads = _openmp_effective_n_threads()
        chunk = sklearn.get_config().get('pairwise_dist_chunk_size', 256)
        if type(chunk) is not int or not 20 <= chunk <= 256:
            return None, 'unreviewed native chunk size'
        # Keep the exact same query chunks and Y traversal for both calls.
        # ArgKmin uses auto; class-mode uses parallel_on_X in reviewed versions.
        if len(X) <= len(fitted) and len(X) <= 4 * chunk * max(old_threads, native):
            return None, 'query too small to guarantee same native reduction strategy'
        if native == old_threads:
            return None, 'native thread count already requested'
        budget = native
    else:
        return None, 'route not enabled'
    resources = _resources()
    if resources is None:
        return None, 'resource accounting unavailable'
    cpu, memory = resources
    # Allow baseline temporary output/row norms and conservative per-thread
    # scratch headroom. No extra training or query matrix copies are requested.
    reserve = (
        (512 + 64 * budget) * _MIB
        + 32 * len(fitted)
        + 8 * len(X) * (4 * getattr(model, "n_neighbors") + 2 * len(model.classes_))
    )
    if budget > cpu or memory < reserve:
        return None, 'insufficient CPU or memory headroom'
    return (route, budget), 'eligible'


def predict_knn(model, X, config=None, method='predict', *, _audit=None):
    """Run the unchanged public API with a scoped, optionally tuned scheduler.

    Never catches estimator errors or retries completed work. The model itself
    is unchanged. Tree paths retain the original call.
    The opt-in assumes a quiescent sequential owner; not for concurrent fits.
    """
    original = getattr(model, method)
    if type(model) is not KNeighborsClassifier:
        return original(X)
    native, profile = _settings(config)
    if not (native or profile or _audit is not None):
        return original(X)
    plan, reason = _plan(model, X, config, native)
    if method not in ('predict', 'predict_proba', 'kneighbors'):
        plan, reason = None, 'unsupported method'
    info = {
        'route': getattr(model, '_fit_method', None),
        'reason': reason,
        'threads': plan[1] if plan else None,
        'method': method,
        'fit_shape': getattr(getattr(model, '_fit_X', None), 'shape', None),
        'weights': str(getattr(model, "weights")),
        'metric': str(getattr(model, 'effective_metric_', None)),
        'shape': getattr(X, 'shape', None),
        'dtype': str(getattr(X, 'dtype', None)),
        'sklearn': sklearn.__version__,
        'applied': False,
    }
    if profile:
        info['pools_before'] = threadpool_info()
    start = time.perf_counter()
    try:
        if plan and plan[0] == 'brute':
            from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

            with threadpool_limits(limits=plan[1], user_api='openmp'):
                info['effective_threads'] = _openmp_effective_n_threads()
                if info['effective_threads'] == plan[1]:
                    info['applied'] = True
                    if profile:
                        info['pools_during'] = threadpool_info()
                    return original(X)
            info['reason'] = 'native runtime did not honor requested budget'
        return original(X)
    finally:
        info['seconds'] = time.perf_counter() - start
        if _audit is not None:
            _audit.update(info)
        if profile:
            info['pools_after'] = threadpool_info()
            print('[KNN INFERENCE] ' + json.dumps(info), file=sys.stderr, flush=True)
