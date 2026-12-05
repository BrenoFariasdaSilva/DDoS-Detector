#!/usr/bin/env python3
"""Isolated fixed-mask benchmark; never opens a production GA state store.

Run separately in each source checkout with identical prepared NPZ, parameters,
Python environment and CPU affinity. NPZ must contain numeric X and y arrays
from the *training* partition only. The default synthetic data is a smoke test.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402 - direct-script path bootstrap
from threadpoolctl import threadpool_limits  # noqa: E402 - direct-script path bootstrap
from utils.ga_execution import array_digest  # noqa: E402 - direct-script path bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--masks', default='1111,1010,1100')
    parser.add_argument('--budget', type=int, default=16)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--warmups', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--early-stop-folds', type=int, default=3)
    parser.add_argument('--early-stop-acc', type=float, default=0.75)
    parser.add_argument('--candidate', action='store_true')
    args = parser.parse_args()
    if min(args.budget, args.workers, args.repeats) < 1 or args.warmups < 0:
        parser.error('positive budget/workers/repeats and nonnegative warmups required')
    import genetic_algorithm as ga

    if args.data:
        with np.load(args.data, allow_pickle=False) as data:
            X, y = data['X'], data['y']
    else:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(1200, 4))
        y = (X[:, 0] > 0).astype(int)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        parser.error('invalid prepared arrays')
    if any(len(m) != X.shape[1] or set(m) - {'0', '1'} for m in args.masks.split(',')):
        parser.error('mask must be a binary string matching feature count')
    masks = [tuple(map(int, m)) for m in args.masks.split(',')]
    ga.CONFIG = ga.get_default_config()
    ga.CONFIG['execution']['verbose'] = False
    ga.CONFIG['telegram']['enabled'] = False
    ga.CONFIG['genetic_algorithm']['early_stop'].update(folds=args.early_stop_folds, acc_threshold=args.early_stop_acc)
    ga.CONFIG['genetic_algorithm']['multiprocessing'].update(n_jobs=1, hybrid_cpu_budget=args.budget)
    if args.candidate:
        if 'performance_candidate' not in ga.CONFIG['genetic_algorithm']['multiprocessing']:
            parser.error('this source checkout does not support the candidate')
        ga.CONFIG['genetic_algorithm']['multiprocessing']['performance_candidate'] = True
    ga.CPU_PROCESSES = args.workers
    ga.GA_FITNESS_ID = 'isolated-benchmark'
    ga.GA_STORE = None
    times, startup, outputs, budgets, workers = [], [], [], [], []
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(prefix='ga-benchmark-') as scratch:
        for i in range(args.warmups + args.repeats):
            ga.fitness_cache.clear()
            ga.GA_CV_SPLITS = None
            started = time.perf_counter()
            _, pool = ga.create_sweep_results_and_pool(
                len(masks), len(masks), (X, X[:0], y, y[:0], list(range(X.shape[1]))), scratch
            )
            try:
                toolbox, _, _ = ga.setup_genetic_algorithm(X.shape[1], len(masks), pool=pool)
                # Pool processes start lazily; their startup belongs to evaluation time.
                prepared = time.perf_counter()
                ga.evaluate_feature_masks_verbose(masks, toolbox)
                duration = time.perf_counter() - prepared
                values = [list(ga.fitness_cache[m]) for m in masks]
            finally:
                ga.close_shared_pool_safely(pool)
            if i >= args.warmups:
                startup.append(prepared - started)
                times.append(duration)
                outputs.append(values)
                budgets.append(pool.ga_hybrid_budget)
                workers.append(ga.GA_ACTIVE_WORKERS)
    if any(value != outputs[0] for value in outputs):
        raise RuntimeError('Fitness changed between repeats')
    print(
        json.dumps(
            dict(
                source=ga.ga_software_identity(),
                X=array_digest(X),
                y=array_digest(y),
                masks=args.masks,
                budget=args.budget,
                workers=args.workers,
                candidate=args.candidate,
                affinity=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count(),
                early_stop_folds=args.early_stop_folds,
                early_stop_acc=args.early_stop_acc,
                seconds=times,
                median_seconds=statistics.median(times),
                stdev_seconds=statistics.pstdev(times),
                preparation_seconds=startup,
                effective_budgets=budgets,
                effective_workers=workers,
                total_seconds=[a + b for a, b in zip(startup, times)],
                warmups=args.warmups,
                repeats=args.repeats,
                fitness=outputs[0],
            ),
            sort_keys=True,
        )
    )


if __name__ == '__main__':
    main()
