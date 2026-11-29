"""Opt-in GA compute primitives. No evolutionary or scientific parameters."""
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

    supported = (type(model) is RandomForestClassifier and model.n_outputs_ == 1
                 and all(type(tree) is DecisionTreeClassifier for tree in trees))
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
                chunk = trees[start:start + width]
                futures = [pool.submit(tree.predict_proba, X) for tree in chunk]
                for tree, future in zip(chunk, futures):
                    add(tree, future.result())
                # Drop all references before submitting the next bounded wave.
                del future, futures
    result /= len(trees)
    return result


def reserved_results(executor, masks, evaluate, budget, slots, report=None):
    """Coordinator-owned leases, fixed for a mask's lifetime; FIFO admission.

    Never transfer a running task's lease. Failure aborts admission; the caller
    must shut down/join the executor before any further computation. No worker
    holds a shared lock, so a crashed worker cannot strand a semaphore.
    """
    if not 1 <= slots <= budget:
        raise ValueError('invalid reservation budget/slots')
    queue = iter(masks)
    remaining = len(masks)
    active = {}
    reserved = 0
    try:
        while remaining or active:
            count = min(remaining, slots - len(active), budget - reserved)
            if count:
                base, extra = divmod(budget - reserved, count)
                for i in range(count):
                    mask = next(queue)
                    jobs = base + (i < extra)
                    future = executor.submit(evaluate, mask, jobs)
                    active[future] = (mask, jobs)
                    reserved += jobs
                    remaining -= 1
                    if report:
                        report('reserve', mask, jobs, reserved)
            if not active:
                raise RuntimeError('GA reservation scheduler made no progress')
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            # Persistence order is irrelevant; the caller restores input order.
            for future in done:
                mask, jobs = active.pop(future)
                reserved -= jobs
                if report:
                    report('release', mask, jobs, reserved)
                yield mask, future.result()
    finally:
        for future in active:
            future.cancel()
        # Running tasks still own their leases until executor shutdown.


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
            pair.append({'name': filename, 'shape': list(a.shape), 'dtype': a.dtype.str,
                         'digest': array_digest(a)})
        entries.append(pair)
    (folder / 'metadata.json').write_text(json.dumps({'folds': folds, 'y': array_digest(y), 'entries': entries}), encoding='utf-8')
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
            if (list(a.shape) != e['shape'] or a.dtype.str != e['dtype'] or a.ndim != 1
                    or a.dtype.kind not in 'iu' or array_digest(a) != e['digest']):
                raise RuntimeError('invalid GA CV split array')
            arrays.append(a)
        if sum(len(a) for a in arrays) != len(y):
            raise RuntimeError('invalid GA CV split size')
        splits.append(tuple(arrays))
    return splits
