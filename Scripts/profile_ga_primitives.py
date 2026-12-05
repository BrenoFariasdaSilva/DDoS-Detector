#!/usr/bin/env python3
"""Small controlled synthetic RF/split profiling; not a production GA benchmark."""

from typing import Any

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402 - direct-script path bootstrap
import psutil  # noqa: E402 - direct-script path bootstrap
from sklearn.ensemble import RandomForestClassifier  # noqa: E402 - direct-script path bootstrap
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402 - direct-script path bootstrap
from sklearn.model_selection import StratifiedKFold  # noqa: E402 - direct-script path bootstrap
from threadpoolctl import threadpool_limits  # noqa: E402 - direct-script path bootstrap
from utils.ga_performance import (  # noqa: E402 - CLI/path bootstrap
    ordered_tree_probabilities,
    write_shared_splits,
    load_shared_splits,
    cpu_quota_limit,
)  # noqa: E402 - direct-script path bootstrap


def memory_worker(mode, folder, rows, connection):
    with threadpool_limits(limits=1):
        y = np.arange(rows) % 3
        if mode == 'private':
            splits = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(np.zeros((rows, 1)), y))
        else:
            splits = load_shared_splits(folder, y, 10)
        # Touch every mapped page before proportional-memory measurement.
        checksum = sum(int(a.sum()) for pair in splits for a in pair)
        connection.send(checksum)
        connection.recv()
        connection.close()


def split_memory(mode, folder, rows, workers):
    ctx = mp.get_context('spawn')
    processes, connections = [], []
    try:
        for _ in range(workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=memory_worker, args=(mode, folder, rows, child))
            proc.start()
            child.close()
            processes.append(proc)
            connections.append(parent)
        checksums = []
        for conn in connections:
            if not conn.poll(90):
                raise RuntimeError('memory worker startup timeout')
            checksums.append(conn.recv())
        assert len(set(checksums)) == 1
        samples = [psutil.Process(p.pid).memory_full_info() for p in processes]
        return dict(
            rss=sum(x.rss for x in samples),
            pss=sum(getattr(x, 'pss') for x in samples) if all(hasattr(x, 'pss') for x in samples) else None,
            uss=sum(x.uss for x in samples),
            checksum=checksums[0],
        )
    finally:
        for conn in connections:
            try:
                conn.send(True)
            except (BrokenPipeError, OSError):
                pass
            conn.close()
        for proc in processes:
            proc.join(10)
            if proc.is_alive():
                proc.terminate()
                proc.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=6000)
    parser.add_argument('--split-rows', type=int, default=200000)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--memory-workers', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    X = rng.normal(size=(args.rows, 15))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    Xtrain, Xval = X[: -args.rows // 5], X[-args.rows // 5 :]
    ytrain, yval = y[: -args.rows // 5], y[-args.rows // 5 :]
    jobs = min(
        args.jobs,
        cpu_quota_limit(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1),
    )
    times: dict[Any, Any] = {
        name: [] for name in ('fit_serial', 'fit_parallel', 'predict_serial', 'predict_parallel', 'metrics')
    }
    with threadpool_limits(limits=1):
        for i in range(args.repeats + 1):
            models, predictions = [], []
            for n, name in ((1, 'serial'), (jobs, 'parallel')):
                t = time.perf_counter()
                model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=n).fit(Xtrain, ytrain)
                fit = time.perf_counter() - t
                t = time.perf_counter()
                p = ordered_tree_probabilities(model, Xval, np.unique(y), n)
                predict = time.perf_counter() - t
                models.append(model)
                predictions.append(p)
                if i:
                    times['fit_' + name].append(fit)
                    times['predict_' + name].append(predict)
            np.testing.assert_array_equal(predictions[0], predictions[1])
            t = time.perf_counter()
            yp = predictions[0].argmax(1)
            accuracy_score(yval, yp)
            f1_score(yval, yp, average='weighted')
            if i:
                times['metrics'].append(time.perf_counter() - t)
        with tempfile.TemporaryDirectory(prefix='ga-split-profile-') as tmp:
            folder = Path(tmp) / 'splits'
            labels = np.arange(args.split_rows) % 3
            t = time.perf_counter()
            size = write_shared_splits(folder, np.zeros((args.split_rows, 1)), labels, 10)
            split_seconds = time.perf_counter() - t
            private = split_memory('private', folder, args.split_rows, args.memory_workers)
            shared = split_memory('shared', folder, args.split_rows, args.memory_workers)
            assert private['checksum'] == shared['checksum']
    print(
        json.dumps(
            dict(
                rows=args.rows,
                split_rows=args.split_rows,
                jobs=jobs,
                trees=100,
                folds=10,
                warmups=1,
                repeats=args.repeats,
                timings=times,
                medians={k: statistics.median(v) for k, v in times.items()},
                stdev={k: statistics.pstdev(v) for k, v in times.items()},
                exact_probabilities=True,
                shared_split_file_bytes=size,
                shared_split_preparation_seconds=split_seconds,
                memory_workers=args.memory_workers,
                private=private,
                shared=shared,
            ),
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
