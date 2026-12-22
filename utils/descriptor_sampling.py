"""Bounded, replayable sampling against complete cleaned population moments."""

import hashlib
import random

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _groups(frame, labels):
    if labels is None:
        return {None: np.arange(len(frame))}
    if len(labels) != len(frame) or labels.isna().any():
        raise ValueError("Cleaned labels must be present for every row")
    return labels.groupby(labels, sort=False, observed=True).indices


def _quotas(counts, target):
    """Largest remainder using integer arithmetic and first-seen tie order."""
    total = sum(counts.values())
    sizes = {k: target * n // total for k, n in counts.items()}
    order = sorted(counts, key=lambda k: target * counts[k] % total, reverse=True)
    for key in order[: target - sum(sizes.values())]:
        sizes[key] += 1
    return sizes


class _Pool:
    """Uniform rows plus a small set of high-leverage alternatives per class."""

    def __init__(self, count, quota, width, rng):
        size = min(count, 3 * quota)
        self.ordinals = np.asarray(sorted(rng.sample(range(count), size)), dtype=np.int64)
        self.rows = np.empty((size, width))
        self.positions = np.empty(size, dtype=np.int64)
        self.seen = 0
        self.tail_size = min(8, quota, count - size)
        self.tail = np.empty((0, width))
        self.tail_positions = np.empty(0, dtype=np.int64)
        self.energy = np.empty(0)

    def add(self, values, positions, mean, scale):
        start, end = self.ordinals.searchsorted([self.seen, self.seen + len(values)])
        local = self.ordinals[start:end] - self.seen
        self.seen += len(values)
        self.rows[start:end] = values[local]
        self.positions[start:end] = positions[local]
        if self.tail_size and len(local) != len(values):
            # Keep extremes outside the random pool so no row can appear twice.
            scores = ((values - mean) ** 2 / scale).sum(axis=1)
            scores[local] = -np.inf
            take = min(self.tail_size, len(values) - len(local))
            idx = np.argpartition(scores, -take)[-take:]
            scores = np.concatenate([self.energy, scores[idx]])
            best = np.argsort(scores, kind="stable")[-self.tail_size :]
            self.energy = scores[best]
            self.tail = np.vstack([self.tail, values[idx]])[best]
            self.tail_positions = np.concatenate([self.tail_positions, positions[idx]])[best]

    def prepare(self, rng, mean, scale):
        # Shuffle before sorting so equal-distance rows have no input-order bias.
        shuffled = rng.permutation(len(self.rows))
        energy = ((self.rows - mean) ** 2 / scale).sum(axis=1)
        self.order = shuffled[np.argsort(energy[shuffled], kind="stable")]
        if self.tail_size:
            self.rows = np.vstack([self.rows, self.tail])
            self.positions = np.concatenate([self.positions, self.tail_positions])


def _choose(pool, size, stats, scale, rng):
    """Stratify by squared radius, then improve errors via bounded row swaps.

    Optimize only within a class. Each trial is a one-for-one swap, leaving
    quotas unchanged. Recompute actual population variances before accepting.
    """
    if not size:
        return np.empty(0, dtype=int), None
    if size == stats.n_samples_seen_:
        return np.arange(size), 0.0
    chosen = pool.order[(2 * np.arange(size) + 1) * len(pool.order) // (2 * size)]
    expected = stats.var_ / scale
    total = expected.sum()
    if total > 0 and size > 1:
        x = (pool.rows - stats.mean_) / np.sqrt(scale)
        selected = x[chosen]
        mean = selected.mean(axis=0)
        second = np.square(selected).mean(axis=0)
        spare = np.setdiff1d(np.arange(len(x)), chosen, assume_unique=True)
        for _ in range(64):
            loss = np.abs(second - mean**2 - expected).sum()
            if loss <= 0.01 * total:
                break
            out = rng.integers(size, size=256)
            incoming = rng.integers(len(spare), size=256)
            # Include high-leverage alternatives even for large populations.
            incoming[: pool.tail_size] = np.arange(len(spare) - pool.tail_size, len(spare))
            old, new = x[chosen[out]], x[spare[incoming]]
            means = mean + (new - old) / size
            seconds = second + (new**2 - old**2) / size
            losses = np.abs(seconds - means**2 - expected).sum(axis=1)
            best = losses.argmin()
            if losses[best] < loss:
                i, j = out[best], incoming[best]
                chosen[i], spare[j] = spare[j], chosen[i]
                mean, second = means[best], seconds[best]

    actual = StandardScaler().fit(pool.rows[chosen]).var_ / scale
    difference = np.abs(actual - expected).sum()
    if difference == 0:
        return chosen, 0.0
    error = float(difference / total) if total > 0 else None
    return chosen, error if error is not None and np.isfinite(error) else None


def _fingerprint(frame, labels, feature_digest, label_digest):
    """Hash ordered cleaned data in a way independent of batch boundaries."""
    values = np.ascontiguousarray(frame.to_numpy(dtype=np.float64))
    if not np.isfinite(values).all():
        raise ValueError("Non-finite cleaned t-SNE features")
    feature_digest.update(values)
    if labels is not None:
        label_digest.update(pd.util.hash_pandas_object(labels, index=False).to_numpy())
    return values


def _update(stats, values):
    with np.errstate(over="ignore", invalid="ignore"):
        stats.partial_fit(values)
    if not np.isfinite(stats.var_).all() or not np.isfinite(stats.mean_).all():
        raise ValueError("Non-finite population moments")


def sample_stream(batches, initial, seed, record, max_rows):
    """Scan moments and candidates in two passes. Never emit an unverified sample."""
    if initial < 1 or max_rows < 1:
        raise ValueError("t-SNE sample sizes must be positive")
    record.update(attempts=[], selected=0, population=0, selection="stratified squared radius with variance swaps")
    first = (hashlib.sha256(), hashlib.sha256())
    second = (hashlib.sha256(), hashlib.sha256())
    overall = StandardScaler()
    stats: dict[object, StandardScaler] = {}
    columns = None
    print("[t-SNE] Streaming population moments", flush=True)
    for frame, labels in batches():
        if frame.empty:
            continue
        if columns is None:
            columns = frame.columns
            labeled = labels is not None
            name = labels.name if labeled else None
            record.update(features=list(map(str, columns)), label_column=str(name) if labeled else None)
        if not columns.equals(frame.columns) or labeled != (labels is not None):
            raise ValueError("Inconsistent t-SNE schema")
        values = _fingerprint(frame, labels, *first)
        _update(overall, values)
        for key, rows in _groups(frame, labels).items():
            if key not in stats:
                if len(stats) == max_rows:
                    record["reason"] = "More classes than available t-SNE sample rows"
                    return None, None
                stats[key] = StandardScaler()
            _update(stats[key], values[rows])

    if columns is None:
        record.setdefault("reason", "Insufficient usable numeric rows or features for this perplexity")
        return None, None
    counts = {k: int(s.n_samples_seen_) for k, s in stats.items()}
    n = sum(counts.values())
    limit = min(n, max_rows)
    record.update(population=n, effective_limit=limit)
    assert overall.var_ is not None
    scale = np.where(overall.var_ > 0, overall.var_, 1.0)
    random_rows = random.Random(seed)
    rng = np.random.default_rng(seed)
    pools = {k: _Pool(count, (count * limit + n - 1) // n, len(columns), random_rows) for k, count in counts.items()}
    print(f"[t-SNE] Streaming candidates population={n} limit={limit}", flush=True)
    offset = 0
    for frame, labels in batches():
        if frame.empty:
            continue
        if not columns.equals(frame.columns) or labeled != (labels is not None):
            raise ValueError("Inconsistent t-SNE schema")
        values = _fingerprint(frame, labels, *second)
        for key, rows in _groups(frame, labels).items():
            if key not in pools:
                raise ValueError("Population changed between t-SNE passes")
            pools[key].add(values[rows], rows + offset, stats[key].mean_, scale)
        offset += len(frame)
    if any(a.digest() != b.digest() for a, b in zip(first, second)):
        raise ValueError("Population changed between t-SNE passes")
    for key, pool in pools.items():
        if pool.seen != counts[key]:
            raise ValueError("Population changed between t-SNE passes")
        pool.prepare(rng, stats[key].mean_, scale)

    target = min(limit, max(initial, len(stats)))
    while True:
        print(f"[t-SNE] candidate={target}/{n} limit={limit}", flush=True)
        classes: list[dict] = []
        record["attempts"].append({"size": target, "classes": classes})
        picks = {}
        for key, size in _quotas(counts, target).items():
            picks[key], error = _choose(pools[key], size, stats[key], scale, rng)
            passed = error is not None and error <= 0.01
            label = str(key) if labeled else None
            classes.append(
                dict(label=label, population=counts[key], selected=size, relative_error=error, passed=passed)
            )
            score = f"{100 * (1 - error):.6f}%" if error is not None else "unavailable"
            print(
                f"[t-SNE] class={label!r} rows={size}/{counts[key]} variance_agreement={score} pass={passed}",
                flush=True,
            )
        if all(c["passed"] for c in classes):
            break
        if target == limit:
            record["reason"] = "No tested proportional sample met 99% for every class within the row limit"
            return None, None
        target = min(target * 2, limit)

    positions = np.concatenate([pools[k].positions[idx] for k, idx in picks.items()])
    order = np.argsort(positions)
    record["positions_sha256"] = hashlib.sha256(positions[order].astype("<i8", copy=False)).hexdigest()
    record["selected"] = target
    print(f"[t-SNE] selected={target}/{n} all classes verified", flush=True)
    selected = np.vstack([pools[k].rows[idx] for k, idx in picks.items()])
    sampled_labels = None
    if labeled:
        sampled_labels = (
            pd.Series([k for k, idx in picks.items() for _ in idx], name=name).iloc[order].reset_index(drop=True)
        )
    return pd.DataFrame(selected[order], columns=columns), sampled_labels
