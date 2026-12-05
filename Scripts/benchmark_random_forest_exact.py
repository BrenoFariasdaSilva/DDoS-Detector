#!/usr/bin/env python3
"""Isolated exact RF prediction benchmark; no framework cache writes."""

from typing import Any

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import resource
import statistics
import sys
import threading
import time

import joblib
import numpy as np
import psutil
import scipy
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_info, threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.stacking.disk_forest import load_classifier_bundle  # noqa: E402 - direct-script path bootstrap
from utils.stacking.random_forest_prediction import (  # noqa: E402 - CLI/path bootstrap
    predict_random_forest,
    _resources,
    validate_rf_prediction_workers,
)  # noqa: E402 - direct-script path bootstrap

CONFIG: dict[str, Any] = {
    'evaluation': {'n_jobs': 1, 'feature_extraction_n_jobs': 1, 'feature_set_workers': {}},
    'stacking': {'random_forest_performance': {'prediction_workers': 'auto'}},
}


def digest(array):
    if array.dtype.hasobject:
        raise ValueError('Benchmark requires numeric or fixed-width labels')
    h = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    for start in range(0, len(array), 32768):
        h.update(np.ascontiguousarray(array[start : start + 32768]).tobytes())
    return h.hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def measure(fn):
    process = psutil.Process()
    peaks = {'rss': None, 'pss': None, 'uss': None}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                memory = process.memory_full_info()
                for name in peaks:
                    value = getattr(memory, name, None)
                    if value is not None:
                        peaks[name] = max(peaks[name] or 0, value)
            except (OSError, psutil.Error):
                pass
            stop.wait(0.05)

    sampler = threading.Thread(target=sample, daemon=True)
    swap_before = psutil.swap_memory()
    sampler.start()
    start = time.perf_counter()
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        result = fn()
        elapsed = time.perf_counter() - start
        usage_after = resource.getrusage(resource.RUSAGE_SELF)
    finally:
        stop.set()
        sampler.join()
    swap_after = psutil.swap_memory()
    return {
        'seconds': elapsed,
        'peak_sampled_bytes': peaks,
        'process_cpu_seconds': (
            usage_after.ru_utime + usage_after.ru_stime - usage_before.ru_utime - usage_before.ru_stime
        ),
        'major_faults': usage_after.ru_majflt - usage_before.ru_majflt,
        'swap_in_bytes': swap_after.sin - swap_before.sin,
        'swap_out_bytes': swap_after.sout - swap_before.sout,
        'output_sha256': digest(result),
    }


def compare(name, model, query, methods, repeats, synthetic):
    result = {
        'name': name,
        'query_shape': list(query.shape),
        'query_dtype': str(query.dtype),
        'query_sha256': digest(query),
        'parameters': model.get_params(deep=False),
        'methods': {},
    }
    if synthetic:
        before = hashlib.sha256(pickle.dumps(model)).hexdigest()
    for method in methods:
        native = getattr(model, method)
        worker_counts = []

        def candidate():
            audit: dict[Any, Any] = {}
            value = predict_random_forest(model, query, CONFIG, method, _audit=audit)
            if not audit.get('applied'):
                raise RuntimeError(f'Candidate not admitted: {audit}')
            worker_counts.append(audit['workers'])
            return value

        # Separate warmups, then exact baseline repeatability and candidate check.
        ref = digest(native(query))
        if digest(native(query)) != ref or digest(candidate()) != ref:
            raise AssertionError('Baseline repeatability or candidate warmup failed')
        runs: dict[Any, Any] = {'baseline': [], 'candidate': []}
        for i in range(repeats):
            order = [('baseline', lambda: native(query)), ('candidate', candidate)]
            if i % 2:
                order.reverse()
            for key, fn in order:
                entry = measure(fn)
                if entry['output_sha256'] != ref:
                    raise AssertionError(f'{name} {method} {key}: output differs')
                runs[key].append(entry)
        med = {k: statistics.median(r['seconds'] for r in v) for k, v in runs.items()}
        speedup = med['baseline'] / med['candidate']
        peaks = {
            k: {metric: max((r['peak_sampled_bytes'][metric] or 0) for r in v) for metric in ('rss', 'pss', 'uss')}
            for k, v in runs.items()
        }
        # A coarse sampled-memory gate, not an allocation reservation. Host-wide
        # active swap on either side invalidates this controlled comparison.
        memory_ok = all(
            peaks['baseline'][m]
            and peaks['candidate'][m]
            and peaks['candidate'][m] <= peaks['baseline'][m] + max(64 * 1024**2, 0.10 * peaks['baseline'][m])
            for m in ('rss', 'pss', 'uss')
        )
        swap_ok = not any(r['swap_in_bytes'] or r['swap_out_bytes'] for v in runs.values() for r in v)
        result['methods'][method] = {
            'exact': True,
            'baseline_repeatable': True,
            'runs': runs,
            'candidate_worker_counts': worker_counts,
            'median_seconds': med,
            'speedup': speedup,
            'runtime_reduction': 1 - 1 / speedup,
            'max_sampled_bytes': peaks,
            'passes_resource_gate': bool(memory_ok and swap_ok),
            'passes_5_percent_reduction': med['candidate'] <= 0.95 * med['baseline'],
        }
        print(f'{name} {method}: {speedup:.3f}x, exact outputs', flush=True)
    if synthetic:
        result['fitted_pickle_sha256_before'] = before
        result['fitted_pickle_sha256_after'] = hashlib.sha256(pickle.dumps(model)).hexdigest()
        if before != result['fitted_pickle_sha256_after']:
            raise AssertionError('Fitted model mutated')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument(
        '--workers',
        type=validate_rf_prediction_workers,
        default='auto',
        help='Auto or numeric worker cap, subject to normal admission',
    )
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--query-rows', type=int, default=180000)
    parser.add_argument('--method', choices=('predict', 'predict_proba', 'both'), default='both')
    parser.add_argument('--artifact', type=Path, help='Trusted, read-only exported RAM forest bundle')
    parser.add_argument('--query-npy', type=Path, help='Exact already-transformed evaluation inputs, read-only mmap')
    args = parser.parse_args()
    if args.repeats < 3 or bool(args.artifact) != bool(args.query_npy) or args.query_rows < 65536:
        parser.error('Require >=3 repeats, >=65536 query rows and paired artifact/query options')
    if args.output.exists():
        parser.error('Refusing to overwrite an existing output')
    if args.workers in (0, 1):
        parser.error('Benchmark candidate requires auto or a cap of 2-8')
    CONFIG['stacking']['random_forest_performance']['prediction_workers'] = args.workers
    methods = ['predict', 'predict_proba'] if args.method == 'both' else [args.method]
    report = {
        'environment': {
            'python': sys.version,
            'platform': platform.platform(),
            'numpy': np.__version__,
            'scipy': getattr(scipy, '__version__'),
            'sklearn': sklearn.__version__,
            'joblib': getattr(joblib, '__version__'),
            'resource_probe': _resources(),
            'logical_cpus': psutil.cpu_count(),
            'physical_cpus': psutil.cpu_count(logical=False),
            'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        },
        'repeats': args.repeats,
        'requested_workers': args.workers,
        'cases': [],
    }
    with threadpool_limits(limits=1):
        report['environment']['native_pools'] = threadpool_info()
        if args.artifact:
            report['artifact_sha256'] = file_digest(args.artifact)
            model = load_classifier_bundle(args.artifact)['model']
            query = np.load(args.query_npy, mmap_mode='r', allow_pickle=False)
            report['cases'].append(compare('actual-frozen-artifact', model, query, methods, args.repeats, False))
        else:
            for dim, depth, trees, classes, seed in [(48, None, 35, 3, 4), (20, 30, 35, 2, 8), (68, None, 35, 3, 11)]:
                X, y = make_classification(
                    n_samples=10000, n_features=dim, n_informative=15, n_classes=classes, random_state=seed
                )
                X = X.astype('float32')
                X[:, 1] = X[:, 0]
                model = RandomForestClassifier(n_estimators=trees, max_depth=depth, n_jobs=1, random_state=seed).fit(
                    X, y
                )
                query = np.random.default_rng(seed).normal(size=(args.query_rows, dim)).astype('float32')
                report['cases'].append(compare(f'{dim}D-depth-{depth}', model, query, methods, args.repeats, True))
    report['all_pass_speed_gate'] = all(
        m['passes_5_percent_reduction'] for c in report['cases'] for m in c['methods'].values()
    )
    report['all_pass_resource_gate'] = all(
        m['passes_resource_gate'] for c in report['cases'] for m in c['methods'].values()
    )
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, default=str)
        stream.write('\n')
    if not (report['all_pass_speed_gate'] and report['all_pass_resource_gate']):
        raise SystemExit('Speed or resource gate failed; do not enable on this workload.')


if __name__ == '__main__':
    main()
