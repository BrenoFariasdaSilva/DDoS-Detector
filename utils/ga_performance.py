"""Opt-in GA compute primitives. No evolutionary or scientific parameters."""

from concurrent.futures import Future

from typing import Any, cast

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from utils.ga_execution import array_digest


def ordered_tree_probabilities(model, X, classes, jobs=1, buffer_bytes=64 * 1024**2):
    """Same float64 additions as the historical CV predictor, in tree order.

    Each wave retains at most `jobs` probability arrays; use the public tree
    API (including its original validation/conversion) for exact semantics.
    No alternate class mapping: encoded-tree/noncontiguous labels behave as before.
    """
    trees = model.estimators_
    result = np.zeros((X.shape[0], len(classes)), dtype=np.float64)

    def add(tree, probabilities):
        result[:, np.searchsorted(classes, tree.classes_)] += probabilities

    supported = (
        type(model) is RandomForestClassifier
        and model.n_outputs_ == 1
        and all(type(tree) is DecisionTreeClassifier for tree in trees)
    )
    # Conservative allowance for returned probabilities and per-tree dense input
    # conversion; extra internal sklearn workspaces are not a hard RAM guarantee.
    per_tree = max(1, X.shape[0] * (8 * len(classes) + 4 * X.shape[1]))
    width = min(max(1, jobs), max(1, buffer_bytes // per_tree), max(1, len(trees))) if supported else 1
    if width == 1:
        for tree in trees:
            add(tree, tree.predict_proba(X))
    else:
        with ThreadPoolExecutor(max_workers=width) as pool:
            for start in range(0, len(trees), width):
                chunk = trees[start : start + width]
                futures = [pool.submit(tree.predict_proba, X) for tree in chunk]
                for tree, future in zip(chunk, futures):
                    add(tree, future.result())
                # Drop all references before submitting the next bounded wave.
                del future, futures
    result /= len(trees)
    return result


def reserved_results(executor, masks, evaluate, budget, slots, report=None, *, quotas=None):
    """Coordinator-owned leases; FIFO admission and monotone tail redistribution.

    Without quotas, a worker receives a fixed number of jobs. With a manager
    proxy, it receives a slot and reads its quota only at safe fit boundaries.
    Only the coordinator writes quotas. Running leases are never decreased.
    A failed batch must be joined before further computation; a worker cannot
    strand a reservation lock because it never owns one.
    """
    if not 1 <= slots <= budget:
        raise ValueError('invalid reservation budget/slots')
    queue = iter(masks)
    remaining = len(masks)
    active: dict[Future, tuple] = {}
    free_slots = set(range(slots))
    reserved = 0
    try:
        while remaining or active:
            count = min(remaining, len(free_slots), budget - reserved)
            if count:
                base, extra = divmod(budget - reserved, count)
                for i in range(count):
                    mask = next(queue)
                    jobs = base + (i < extra)
                    slot = min(free_slots)
                    free_slots.remove(slot)
                    if quotas is not None:
                        quotas[slot] = jobs
                    future = executor.submit(evaluate, mask, jobs if quotas is None else slot)
                    active[future] = (mask, slot, jobs)
                    reserved += jobs
                    remaining -= 1
                    if report:
                        report('reserve', mask, jobs, reserved)
            if not active:
                raise RuntimeError('GA reservation scheduler made no progress')
            if quotas is not None and not remaining and reserved < budget:
                extra, remainder = divmod(budget - reserved, len(active))
                for i, (future, (mask, slot, jobs)) in enumerate(sorted(active.items(), key=lambda entry: entry[1][1])):
                    increase = extra + (i < remainder)
                    if increase:
                        quotas[slot] = jobs + increase
                        active[future] = (mask, slot, jobs + increase)
                        reserved += increase
                        if report:
                            report('increase', mask, jobs + increase, reserved)
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                mask, slot, jobs = active.pop(future)
                reserved -= jobs
                free_slots.add(slot)
                if quotas is not None:
                    del quotas[slot]
                if report:
                    report('release', mask, jobs, reserved)
                yield mask, future.result()
    finally:
        for future in active:
            future.cancel()
        # Running tasks still own their leases until executor shutdown. In
        # particular, do not remove their quotas from the manager proxy here.


def cpu_quota_limit(available):
    """Best-effort Linux cgroup-v2 cap, including ancestor quotas."""
    try:
        relative = next(
            line.split(':', 2)[2]
            for line in Path('/proc/self/cgroup').read_text().splitlines()
            if line.startswith('0::')
        )
        root = Path('/sys/fs/cgroup')
        path = root / relative.lstrip('/')
        if not path.is_dir():
            path = root  # cgroup namespace exposes a remapped mount root
        for directory in (path, *path.parents):
            if directory != root and root not in directory.parents:
                break
            quota_file = directory / 'cpu.max'
            if quota_file.is_file():
                quota, period = quota_file.read_text().split()
                if quota != 'max':
                    available = min(available, max(1, int(quota) // int(period)))
    except (OSError, ValueError, StopIteration):
        pass  # Affinity remains the portable fallback.
    return available


def write_shared_splits(folder, X, y, folds):
    """Publish a private sweep-local immutable split set, one fold at a time."""
    from sklearn.model_selection import StratifiedKFold

    folder = Path(folder)
    folder.mkdir()
    entries = []
    for i, (train, val) in enumerate(StratifiedKFold(n_splits=folds, shuffle=True, random_state=42).split(X, y)):
        pair = []
        for name, a in (('train', train), ('val', val)):
            filename = f'{i}-{name}.npy'
            np.save(folder / filename, a, allow_pickle=False)
            pair.append({'name': filename, 'shape': list(a.shape), 'dtype': a.dtype.str, 'digest': array_digest(a)})
        entries.append(pair)
    (folder / 'metadata.json').write_text(
        json.dumps({'folds': folds, 'y': array_digest(y), 'entries': entries}), encoding='utf-8'
    )
    return sum((folder / e['name']).stat().st_size for pair in entries for e in pair)


def load_shared_splits(folder, y, folds):
    folder = Path(folder)
    metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['folds'] != folds or metadata['y'] != array_digest(y) or len(metadata['entries']) != folds:
        raise RuntimeError('incompatible shared GA CV split metadata')
    splits = []
    for i, pair in enumerate(metadata['entries']):
        if len(pair) != 2:
            raise RuntimeError('invalid GA CV split pair')
        arrays = []
        for name, e in zip(('train', 'val'), pair):
            filename = f'{i}-{name}.npy'
            if e['name'] != filename:
                raise RuntimeError('invalid GA CV split path')
            a = np.load(folder / filename, mmap_mode='r', allow_pickle=False)
            if (
                list(a.shape) != e['shape']
                or a.dtype.str != e['dtype']
                or a.ndim != 1
                or a.dtype.kind not in 'iu'
                or array_digest(a) != e['digest']
            ):
                raise RuntimeError('invalid GA CV split array')
            arrays.append(a)
        if sum(len(a) for a in arrays) != len(y):
            raise RuntimeError('invalid GA CV split size')
        splits.append(tuple(arrays))
    return splits


def fit_with_reserved_jobs(model, X, y, jobs):
    """Parallelize only RF fitting; restore original serialized n_jobs."""
    if type(model) is not RandomForestClassifier or jobs <= 1:
        return model.fit(X, y)
    from joblib import parallel_backend
    from threadpoolctl import threadpool_limits

    original = getattr(model, "n_jobs")
    try:
        setattr(model, "n_jobs", jobs)
        with threadpool_limits(limits=1), cast(Any, parallel_backend)('threading'):
            return model.fit(X, y)
    finally:
        setattr(model, "n_jobs", original)
