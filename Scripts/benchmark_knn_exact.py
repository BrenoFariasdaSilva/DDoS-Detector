#!/usr/bin/env python3
"""Isolated native KNN benchmark; no production caches or model writes.

Use exact preprocessed arrays exported from a separate diagnostic run, or the
synthetic default. Set the baseline's thread environment BEFORE starting Python.
"""

from typing import Any

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402 - direct-script path bootstrap
import scipy  # noqa: E402 - direct-script path bootstrap
import sklearn  # noqa: E402 - direct-script path bootstrap
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402 - direct-script path bootstrap
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402 - direct-script path bootstrap
from threadpoolctl import threadpool_info  # noqa: E402 - direct-script path bootstrap
from utils.stacking.knn_prediction import predict_knn, _resources  # noqa: E402 - direct-script path bootstrap
from Scripts.benchmark_gradient_boosting_exact import array_hash, timed  # noqa: E402 - direct-script path bootstrap


def digest(value):
    if isinstance(value, tuple):
        return [digest(part) for part in value]
    return array_hash(value)


def rng_digest():
    return hashlib.sha256(repr((random.getstate(), np.random.get_state())).encode()).hexdigest()


def learned(model):
    return {
        'parameters': model.get_params(deep=False),
        'fit_method': model._fit_method,
        'fit_X': digest(model._fit_X),
        'encoded_y': digest(model._y),
        'classes': digest(model.classes_),
        'effective_metric': model.effective_metric_,
        'effective_metric_params': model.effective_metric_params_,
        'n_features': model.n_features_in_,
        'n_samples': model.n_samples_fit_,
    }


def evaluate_case(X, y, Q, truth, k, weights, threads, repeats, warmups):
    model = KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=1)
    start = time.perf_counter()
    model.fit(X, y)
    fit_seconds = time.perf_counter() - start
    initial = learned(model)
    initial_rng = rng_digest()
    config = {
        'evaluation': {'n_jobs': 1, 'feature_extraction_n_jobs': 1},
        'stacking': {'knn_performance': {'native_threads': threads, 'profile': False}},
    }
    # Explicitly avoid inheriting a production candidate environment in the benchmark.
    records: dict[Any, Any] = {'baseline': [], 'candidate': []}
    reference = {}
    mismatches = []

    def call(method, mode):
        audit: dict[Any, Any] = {}
        fn = (
            getattr(model, method)
            if mode == 'baseline'
            else lambda data: predict_knn(model, data, config, method, _audit=audit)
        )
        return fn(Q), audit

    for _ in range(warmups):
        for mode in ('baseline', 'candidate'):
            result, _ = call('predict', mode)
            del result
    for repeat in range(repeats):
        for mode in (('baseline', 'candidate') if repeat % 2 == 0 else ('candidate', 'baseline')):
            (result, audit), measurement = timed(lambda: call('predict', mode))
            value = digest(result)
            metrics = (
                {
                    'confusion': confusion_matrix(truth, result, labels=model.classes_).tolist(),
                    'macro_f1': f1_score(truth, result, average='macro', zero_division=0),
                }
                if truth is not None
                else None
            )
            if 'predict' not in reference:
                reference['predict'] = (value, metrics)
            if (value, metrics) != reference['predict']:
                mismatches.append([repeat, mode, 'predict/metrics'])
            records[mode].append({'repeat': repeat, 'digest': value, 'metrics': metrics, 'audit': audit, **measurement})
            del result
    # Run all scientific equality checks on the identical, full ordered query.
    # No second full distance/neighbor output is kept while comparing hashes.
    checks = {}
    for method in ('kneighbors', 'predict_proba'):
        values = []
        for mode in ('baseline', 'baseline', 'candidate'):
            result, audit = call(method, mode)
            values.append({'digest': digest(result), 'audit': audit})
            del result
        checks[method] = values
        if any(v['digest'] != values[0]['digest'] for v in values[1:]):
            mismatches.append([method, 'digest'])
        if not values[-1]['audit'].get('applied'):
            mismatches.append([method, 'candidate not applied'])
    state_equal = learned(model) == initial
    rng_equal = rng_digest() == initial_rng
    baseline = statistics.median(t['seconds'] for t in records['baseline'])
    candidate = statistics.median(t['seconds'] for t in records['candidate'])
    applied = all(t['audit'].get('applied') for t in records['candidate'])
    rss = {mode: max((t['peak_rss'] or 0) for t in entries) for mode, entries in records.items()}
    memory_ok = bool(
        rss['baseline']
        and rss['candidate']
        and rss['candidate'] <= rss['baseline'] + max(64 * 1024**2, 0.1 * rss['baseline'])
    )
    accepted = bool(
        not mismatches and applied and state_equal and rng_equal and memory_ok and candidate <= 0.95 * baseline
    )
    return {
        'shape_train': X.shape,
        'shape_query': Q.shape,
        'dtype': str(X.dtype),
        'input_digests': {
            'train': digest(X),
            'labels': digest(y),
            'query': digest(Q),
            'truth': digest(truth) if truth is not None else None,
        },
        'learned': initial,
        'fit_seconds': fit_seconds,
        'state_equal': state_equal,
        'rng_equal': rng_equal,
        'records': records,
        'exact_checks': checks,
        'mismatches': mismatches,
        'applied': applied,
        'baseline_median_seconds': baseline,
        'candidate_median_seconds': candidate,
        'speedup': baseline / candidate,
        'reduction_fraction': 1 - candidate / baseline,
        'memory_ok': memory_ok,
        'peak_rss': rss,
        'accepted': accepted,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--threads', type=int, required=True)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--seed', type=int, default=31)
    p.add_argument('--features', type=int, nargs='+', default=[20, 48, 68])
    p.add_argument('--train-rows', type=int, default=12000)
    p.add_argument('--query-rows', type=int, default=4600)
    p.add_argument('--dtype', choices=['float32', 'float64'], default='float64')
    p.add_argument('--train')
    p.add_argument('--labels')
    p.add_argument('--query')
    p.add_argument('--truth')
    p.add_argument('--variant', choices=['both', 'default', 'optimized'], default='both')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.threads < 1 or a.repeats < 3 or a.warmups < 1:
        p.error('positive thread count, at least three repeats and one warmup required')
    if any((a.train, a.labels, a.query, a.truth)) and not all((a.train, a.labels, a.query)):
        p.error('provide --train --labels --query together, optionally --truth; .npy files only')
    for key in ('DDOS_KNN_NATIVE_THREADS', 'DDOS_KNN_PROFILE'):
        os.environ.pop(key, None)
    out: dict[str, Any] = {
        'environment': {
            'python': sys.version,
            'platform': platform.platform(),
            'sklearn': sklearn.__version__,
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'pools': threadpool_info(),
            'resources': _resources(),
            'thread_env': {
                key: os.getenv(key) for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
            },
        },
        'arguments': vars(a),
        'cases': [],
    }
    if a.train:

        def load(file):
            return np.load(file, mmap_mode='r', allow_pickle=False)

        cases = [(load(a.train), load(a.labels), load(a.query), load(a.truth) if a.truth else None)]
    else:
        rng = np.random.default_rng(a.seed)

        def generated():
            for d in a.features:
                X = rng.normal(size=(a.train_rows, d)).astype(a.dtype)
                Q = rng.normal(size=(a.query_rows, d)).astype(a.dtype)
                y = rng.choice([0, 1, 2], len(X), p=[0.7, 0.2, 0.1])
                truth = rng.choice([0, 1, 2], len(Q))
                yield X, y, Q, truth

        cases = generated()
    variants = [(5, 'uniform'), (11, 'distance')]
    if a.variant != 'both':
        variants = [variants[0 if a.variant == 'default' else 1]]
    destination = Path(a.output)
    if destination.exists():
        p.error('output already exists; choose a fresh path')
    for X, y, Q, truth in cases:
        for k, weights in variants:
            try:
                case = evaluate_case(X, y, Q, truth, k, weights, a.threads, a.repeats, a.warmups)
            except Exception as error:
                case = {'shape_train': X.shape, 'weights': weights, 'accepted': False, 'error': repr(error)}
            out['cases'].append(case)
            print(f'{X.shape[1]}D {weights}: speedup={case.get("speedup")}, accepted={case["accepted"]}', flush=True)
    destination.write_text(json.dumps(out, indent=2, default=str) + '\n')
    return 0 if all(c['accepted'] for c in out['cases']) else 1


if __name__ == '__main__':
    sys.exit(main())
