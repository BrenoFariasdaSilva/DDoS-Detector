"""Automatically admitted exact row-parallel inference for ordinary in-memory sklearn forests.

Each worker calls the unchanged public estimator API with n_jobs=1 on disjoint
rows. No tree-parallel floating-point reduction, model mutation, or new process.
"""

from typing import cast

from contextlib import AbstractContextManager

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import sys
import threading
import time

import numpy as np
import sklearn
from joblib.parallel import get_active_backend, LokyBackend, ThreadingBackend, SequentialBackend
from sklearn.ensemble import RandomForestClassifier

# Reuse the existing fail-closed CPU affinity/cgroup/available-memory probe.
from classifiers._knn_prediction import _resources
from utils.stacking.process_titles import base_title, thread_target

_SUPPORTED = {'1.7.0', '1.8.0'}
_BLOCK_ROWS = 32768
_MIB = 1024**2


# The default is deliberately bounded, not all CPUs. Explicit caps remain
# subject to the same admission policy; 0/1 preserve the original API.
_AUTO_CAP = 4
_MAX_WORKERS = 8


def validate_rf_prediction_workers(value):
    """Accept YAML integers or CLI decimal strings, or the literal 'auto'."""
    if type(value) is str:
        if value == 'auto':
            return value
        if value in tuple(str(i) for i in range(_MAX_WORKERS + 1)):
            return int(value)
    if type(value) is int and 0 <= value <= _MAX_WORKERS:
        return value
    raise ValueError('random_forest_performance.prediction_workers must be auto or an integer from 0 to 8')


def resolve_rf_prediction_settings(config, cli_args=None):
    """Resolve the effective operational settings (CLI > YAML > defaults)."""
    section = (config or {}).get('stacking', {}).get('random_forest_performance', {})
    if not isinstance(section, dict):
        raise ValueError('stacking.random_forest_performance must be a mapping')
    workers = getattr(cli_args, 'rf_prediction_workers', None)
    profile = getattr(cli_args, 'rf_profile', None)
    workers = validate_rf_prediction_workers(section.get('prediction_workers', 'auto') if workers is None else workers)
    profile = section.get('profile', False) if profile is None else profile
    if type(profile) is not bool:
        raise ValueError('stacking.random_forest_performance.profile must be a boolean')
    return {**section, 'prediction_workers': workers, 'profile': profile}


def _plan(model, X, config, method, requested):
    if sklearn.__version__ not in _SUPPORTED:
        return 1, 'unreviewed sklearn version'
    evaluation = (config or {}).get('evaluation', {})
    workers = evaluation.get('feature_set_workers', {})
    if (
        threading.current_thread() is not threading.main_thread()
        or multiprocessing.parent_process() is not None
        or evaluation.get('n_jobs', 1) != 1
        or evaluation.get('feature_extraction_n_jobs', 1) != 1
        or not isinstance(workers, dict)
        or any(workers.values())
        or model.n_jobs != 1
    ):
        return 1, 'requires sequential single-job owner'
    # A custom joblib backend may not preserve normal n_jobs=1 semantics.
    backend, _ = get_active_backend()
    if type(backend) not in (LokyBackend, ThreadingBackend, SequentialBackend):
        return 1, 'custom joblib backend'
    # In particular, do not row-block DiskForestTrees: that would reread every
    # compressed tree for every block, and parallel reads add private tree RAM.
    trees = getattr(model, 'estimators_', None)
    if type(trees) is not list or not trees or len(trees) != model.n_estimators:
        return 1, 'requires fitted in-memory forest'
    if (
        method not in ('predict', 'predict_proba')
        or getattr(model, 'n_outputs_', None) != 1
        or hasattr(model, 'feature_names_in_')
        or type(X) not in (np.ndarray, np.memmap)
        or X.ndim != 2
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or not (X.flags.c_contiguous or X.flags.f_contiguous)
        or X.shape[1] != getattr(model, 'n_features_in_', None)
        or len(X) < 2 * _BLOCK_ROWS
    ):
        return 1, 'unsupported input or small query'
    resources = _resources()
    if resources is None:
        return 1, 'resource accounting unavailable'
    cpus, available = resources
    classes = len(model.classes_)
    # Keep one logical CPU free when possible; a two-CPU host can use two.
    cpu_budget = cpus - 1 if cpus > 2 else cpus
    cap = _AUTO_CAP if requested == 'auto' else requested
    # Require at least one full block per lane to avoid creating idle workers.
    max_lanes = min(cap, cpu_budget, len(X) // _BLOCK_ROWS)
    # Include full output, conservative per-block scratch/copy estimates,
    # allocator/thread headroom, and keep half of currently available memory
    # untouched. This is admission accounting, not an OS memory reservation.
    per_row = 8 * X.shape[1] + 32 * classes + 32 + model.classes_.dtype.itemsize
    output_per_row = 8 * classes if method == 'predict_proba' else model.classes_.dtype.itemsize
    fixed = 512 * _MIB + 2 * len(X) * output_per_row
    per_lane = 64 * _MIB + 2 * _BLOCK_ROWS * per_row
    memory_budget = max(0, (available // 2 - fixed) // per_lane)
    lanes = min(max_lanes, memory_budget)
    if lanes < 2:
        return 1, 'insufficient CPU or memory headroom'
    return int(lanes), 'eligible'


def _predict_rows(model, X, method, cancellation_check, workers):
    original = getattr(model, method)
    shape = (len(X), len(model.classes_)) if method == 'predict_proba' else (len(X),)
    dtype = np.float64 if method == 'predict_proba' else model.classes_.dtype
    result = np.empty(shape, dtype=dtype)
    sklearn_config = sklearn.get_config()

    def block(start):
        # sklearn's configuration is thread-local; preserve caller settings.
        with cast(AbstractContextManager, sklearn.config_context(**sklearn_config)):
            return original(X[start : start + _BLOCK_ROWS])

    predict = thread_target(block, 'RF') if base_title() else block
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='rf-predict') as pool:
        # Submit at most workers blocks, never queue the entire dataset. Await and
        # release the wave before proceeding. Context exit joins on every failure.
        for start in range(0, len(X), workers * _BLOCK_ROWS):
            if cancellation_check is not None:
                cancellation_check()
            starts = range(start, min(start + workers * _BLOCK_ROWS, len(X)), _BLOCK_ROWS)
            pending = [(offset, pool.submit(predict, offset)) for offset in starts]
            for offset, future in pending:
                values = future.result()
                result[offset : offset + len(values)] = values
                del values
            del pending, future
    return result


def predict_random_forest(model, X, config=None, method='predict', *, cancellation_check=None, _audit=None):
    """Use auto-admitted row parallelism, otherwise preserve native inference.

    Parallelism requires a quiescent, exclusive sequential experiment owner. The
    resource probe is a snapshot, not a reservation against other processes.
    Exceptions from prediction propagate after all workers have stopped.
    """
    original = getattr(model, method)
    if type(model) is not RandomForestClassifier:
        return original(X)
    settings = resolve_rf_prediction_settings(config)
    requested, profile = settings['prediction_workers'], settings['profile']
    if requested in (0, 1) and not (profile or _audit is not None):
        return original(X)
    workers, reason = _plan(model, X, config, method, requested) if requested not in (0, 1) else (1, 'disabled')
    audit = {
        'applied': workers > 1,
        'reason': reason,
        'workers': workers,
        'requested_workers': requested,
        'block_rows': _BLOCK_ROWS,
        'method': method,
        'shape': getattr(X, 'shape', None),
        'sklearn': sklearn.__version__,
    }
    start = time.perf_counter()
    try:
        result = _predict_rows(model, X, method, cancellation_check, workers) if workers > 1 else original(X)
        audit['outcome'] = 'completed'
        return result
    except BaseException:
        audit['outcome'] = 'failed'
        raise
    finally:
        audit['elapsed_seconds'] = time.perf_counter() - start
        if _audit is not None:
            _audit.update(audit)
        if profile:
            print('[RF PREDICTION] ' + json.dumps(audit), file=sys.stderr, flush=True)
