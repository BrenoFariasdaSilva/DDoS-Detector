"""Opt-in exact row-parallel inference for ordinary in-memory sklearn forests.

Each worker calls the unchanged public estimator API with n_jobs=1 on disjoint
rows. No tree-parallel floating-point reduction, model mutation, or new process.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
import sys
import threading
import time

import numpy as np
import sklearn
from joblib.parallel import get_active_backend, LokyBackend, ThreadingBackend, SequentialBackend
from sklearn.ensemble import RandomForestClassifier

# Reuse the existing fail-closed CPU affinity/cgroup/available-memory probe.
from utils.stacking.knn_prediction import _resources

_SUPPORTED = {'1.7.0', '1.8.0'}
_BLOCK_ROWS = 32768
_MIB = 1024 ** 2


def _settings(config):
    section = (config or {}).get('stacking', {}).get('random_forest_performance', {})
    if not isinstance(section, dict):
        section = {}
    # Only two lanes are offered; do not accept arbitrary pool sizes.
    value = os.environ.get('DDOS_RF_PREDICTION_WORKERS', section.get('prediction_workers', 0))
    enabled = ((type(value) is int and value == 2) or
               (type(value) is str and value == '2'))
    profile = os.environ.get('DDOS_RF_PROFILE', '1' if section.get('profile', False) is True else '0') == '1'
    return enabled, profile


def _plan(model, X, config, method):
    if sklearn.__version__ not in _SUPPORTED:
        return 'unreviewed sklearn version'
    evaluation = (config or {}).get('evaluation', {})
    workers = evaluation.get('feature_set_workers', {})
    if (threading.current_thread() is not threading.main_thread() or
            multiprocessing.parent_process() is not None or
            evaluation.get('n_jobs', 1) != 1 or
            evaluation.get('feature_extraction_n_jobs', 1) != 1 or
            not isinstance(workers, dict) or any(workers.values()) or
            model.n_jobs != 1):
        return 'requires sequential single-job owner'
    # A custom joblib backend may not preserve normal n_jobs=1 semantics.
    backend, _ = get_active_backend()
    if type(backend) not in (LokyBackend, ThreadingBackend, SequentialBackend):
        return 'custom joblib backend'
    # In particular, do not row-block DiskForestTrees: that would reread every
    # compressed tree for every block, and parallel reads add private tree RAM.
    trees = getattr(model, 'estimators_', None)
    if type(trees) is not list or not trees or len(trees) != model.n_estimators:
        return 'requires fitted in-memory forest'
    if (method not in ('predict', 'predict_proba') or
            getattr(model, 'n_outputs_', None) != 1 or
            hasattr(model, 'feature_names_in_') or
            type(X) not in (np.ndarray, np.memmap) or X.ndim != 2 or
            X.dtype not in (np.dtype('float32'), np.dtype('float64')) or
            not (X.flags.c_contiguous or X.flags.f_contiguous) or
            X.shape[1] != getattr(model, 'n_features_in_', None) or
            len(X) < 2 * _BLOCK_ROWS):
        return 'unsupported input or small query'
    resources = _resources()
    if resources is None:
        return 'resource accounting unavailable'
    cpus, available = resources
    classes = len(model.classes_)
    # Full output + two blocks of input conversions, tree probabilities,
    # accumulation, argmax and output. Double the estimate and reserve 512 MiB
    # for transient allocations. Trees and input are shared, never copied by us.
    per_row = 8 * X.shape[1] + 32 * classes + 32 + model.classes_.dtype.itemsize
    output_per_row = 8 * classes if method == 'predict_proba' else model.classes_.dtype.itemsize
    reserve = 512 * _MIB + 2 * (2 * _BLOCK_ROWS * per_row + len(X) * output_per_row)
    if cpus < 2 or available < reserve:
        return 'insufficient CPU or memory headroom'
    return None


def _predict_rows(model, X, method, cancellation_check):
    original = getattr(model, method)
    shape = (len(X), len(model.classes_)) if method == 'predict_proba' else (len(X),)
    dtype = np.float64 if method == 'predict_proba' else model.classes_.dtype
    result = np.empty(shape, dtype=dtype)
    sklearn_config = sklearn.get_config()

    def block(start):
        # sklearn's configuration is thread-local; preserve caller settings.
        with sklearn.config_context(**sklearn_config):
            return original(X[start:start + _BLOCK_ROWS])

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='rf-predict') as pool:
        # Submit at most two blocks, never queue the entire dataset. Await and
        # release both before proceeding. Context exit joins on every failure.
        for start in range(0, len(X), 2 * _BLOCK_ROWS):
            if cancellation_check is not None:
                cancellation_check()
            starts = range(start, min(start + 2 * _BLOCK_ROWS, len(X)), _BLOCK_ROWS)
            pending = [(offset, pool.submit(block, offset)) for offset in starts]
            for offset, future in pending:
                values = future.result()
                result[offset:offset + len(values)] = values
                del values
            del pending, future
    return result


def predict_random_forest(model, X, config=None, method='predict', *, cancellation_check=None, _audit=None):
    """Preserve native inference by default and on all unsupported routes.

    Opt-in requires a quiescent, exclusive sequential experiment owner. The
    resource probe is a snapshot, not a reservation against other processes.
    Exceptions from prediction propagate after both workers have stopped.
    """
    original = getattr(model, method)
    if type(model) is not RandomForestClassifier:
        return original(X)
    enabled, profile = _settings(config)
    if not (enabled or profile or _audit is not None):
        return original(X)
    reason = _plan(model, X, config, method) if enabled else 'disabled'
    audit = {'applied': reason is None, 'reason': reason or 'eligible',
             'workers': 2 if reason is None else 1, 'block_rows': _BLOCK_ROWS,
             'method': method, 'shape': getattr(X, 'shape', None), 'sklearn': sklearn.__version__}
    start = time.perf_counter()
    try:
        result = (_predict_rows(model, X, method, cancellation_check) if reason is None else original(X))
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
