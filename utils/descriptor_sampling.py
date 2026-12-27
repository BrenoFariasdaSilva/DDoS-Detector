"""Bounded, replayable sampling against complete cleaned population moments."""

import base64
from decimal import Decimal
import hashlib
import random
import zlib

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def variance_tolerance(percent):
    """Convert a percentage to inclusive relative error without cancellation at 95%."""
    if type(percent) not in (int, float) or not 0 < percent <= 100:
        raise ValueError("dataset_descriptor.tsne_variability_percent must be a number in (0, 100]")
    return float((100 - Decimal(str(percent))) / 100)


def target_label(percent):
    return str(percent).removesuffix(".0") + "%"


def _fixed_batches(batches):
    """Normalize reduction order and tie breaking independently of CSV chunk sizes."""
    columns = None
    used = 0
    for frame, labels in batches():
        if frame.empty:
            continue
        if columns is None:
            columns = frame.columns
            capacity = max(1, min(16384, 2**20 // len(columns)))
            data: np.ndarray = np.empty((capacity, len(columns)), dtype=np.float64)
            labeled = labels is not None
            name = labels.name if labeled else None
            targets: np.ndarray = np.empty(capacity, dtype=object)
        if not columns.equals(frame.columns) or labeled != (labels is not None):
            raise ValueError("Inconsistent t-SNE schema")
        if labeled and (len(labels) != len(frame) or labels.name != name or labels.isna().any()):
            raise ValueError("Cleaned labels must be present for every row")
        start = 0
        while start < len(frame):
            take = min(capacity - used, len(frame) - start)
            block = slice(start, start + take)
            data[used : used + take] = frame.iloc[block].to_numpy(dtype=np.float64)
            if labeled:
                targets[used : used + take] = labels.iloc[block].to_numpy()
            used += take
            start += take
            if used == capacity:
                yield pd.DataFrame(data, columns=columns), pd.Series(targets, name=name) if labeled else None
                used = 0
    if used:
        yield pd.DataFrame(data[:used], columns=columns), pd.Series(targets[:used], name=name) if labeled else None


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


def _quota_bounds(counts, stats, limit, record):
    """Necessary Hamilton allocation bounds, independent of which rows are picked.

    If k extra seats are allocated, fractional remainders sum to k. The
    first k-1 can contribute at most k-1, so the kth largest remainder is
    at least 1 / number_of_classes. This bound remains safe even when
    increasing the total *reduces* a class's quota (the Alabama paradox).
    """
    n = sum(counts.values())
    groups = len(counts)
    bounds = []
    for key, count in counts.items():
        required = 2 if np.any(stats[key].var_ > 0) else 1
        divisor = groups * count
        minimum = (((required - 1) * groups + 1) * n + divisor - 1) // divisor
        maximum = (limit * divisor + (groups - 1) * n) // (groups * n)
        bounds.append(
            dict(
                label=None if key is None else str(key),
                population=count,
                minimum_rows=required,
                minimum_total=minimum,
                maximum_rows=maximum,
            )
        )
    lower = max(sum(b["minimum_rows"] for b in bounds), max(b["minimum_total"] for b in bounds))
    record.update(quota_bounds=bounds, minimum_sample_bound=lower, quota_infeasible=lower > limit)
    return lower


def _reject_quotas(counts, target, limit, record):
    """Explain an impossible allocation without materializing any candidate rows."""
    lower = record["minimum_sample_bound"]
    record["reason"] = (
        f"{target_label(record.get('tsne_variability_percent', 95))} requires all classes and two rows per nonconstant"
        f" class. Proportional sampling needs at least {lower} total rows, limit={limit}"
    )
    for size in sorted({target, limit}):
        print(f"[t-SNE] candidate={size} quota-only lower_bound={lower}", flush=True)
        classes = []
        for quota, bound in zip(_quotas(counts, size).values(), record["quota_bounds"]):
            # One observation always has zero variance. Never claim a measured
            # pass for an untested class even if its quota could be adequate.
            deficient = quota < bound["minimum_rows"]
            error = 1.0 if deficient and quota == 1 else None
            reason = "insufficient proportional quota" if deficient else "not tested"
            classes.append(
                dict(
                    label=bound["label"],
                    population=bound["population"],
                    selected=quota,
                    passed=False,
                    relative_error=error,
                    reason=reason,
                )
            )
            if deficient:
                score = "0%" if error is not None else "unavailable"
                print(
                    f"[t-SNE] class={bound['label']!r} quota={quota} minimum={bound['minimum_rows']} "
                    f"variance_agreement={score} pass=False",
                    flush=True,
                )
        record["attempts"].append(dict(size=size, classes=classes, quota_only=True))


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
        self.tail_positions: np.ndarray = np.empty(0, dtype=np.int64)
        self.energy = np.empty(0)
        # Also retain a row per influential feature. A rare flag can be
        # invisible among the highest joint energies from correlated columns.
        self.width = min(width, 128, quota, count - size)
        self.extreme = np.empty((self.width, width))
        self.extreme_positions = np.empty(self.width, dtype=np.int64)
        self.maximum = np.full(self.width, -np.inf)

    def add(self, values, positions, stats, scale):
        start, end = self.ordinals.searchsorted([self.seen, self.seen + len(values)])
        local = self.ordinals[start:end] - self.seen
        self.seen += len(values)
        self.rows[start:end] = values[local]
        self.positions[start:end] = positions[local]
        if self.tail_size and len(local) != len(values):
            # Keep extremes outside the random pool so no row can appear twice.
            energy = (values - stats.mean_) ** 2 / scale
            energy[local] = -np.inf
            columns = np.argsort(-stats.var_ / scale, kind="stable")[: self.width]
            indices = energy[:, columns].argmax(axis=0)
            maxima = energy[indices, columns]
            update = maxima > self.maximum
            self.extreme[update] = values[indices[update]]
            self.extreme_positions[update] = positions[indices[update]]
            self.maximum[update] = maxima[update]
            scores = energy.sum(axis=1)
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
            positions, idx = np.unique(np.concatenate([self.tail_positions, self.extreme_positions]), return_index=True)
            self.rows = np.vstack([self.rows, np.vstack([self.tail, self.extreme])[idx]])
            self.positions = np.concatenate([self.positions, positions])
            self.tail_size = len(idx)
        # When an extreme occurs about once per m rows, a sample near a
        # multiple of m can match its contribution where geometric growth fails.
        peak = np.maximum(abs(self.rows.max(axis=0) - mean), abs(self.rows.min(axis=0) - mean))
        self.peak = peak**2


def _targeted_pairs(pool, chosen, spare, stats, column, residual):
    """Match the dominant variance residual with rows from feature quantiles.

    Match squared deviations around the class mean as a proposal only.
    The caller re-scores swaps with the exact change in sample mean across
    all predictors. Include interior quantiles because the largest retained
    extreme may vastly overshoot the required energy of a smaller sample.
    """

    def energy(rows):
        return (pool.rows[rows, column] - stats.mean_[column]) ** 2

    selected = energy(chosen)
    available = energy(spare)
    # Include narrow upper-tail strata and deterministic endpoints.
    levels = np.array([0, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 0.9999, 1])
    ranks = np.unique((levels * (len(selected) - 1)).astype(int))
    outgoing = np.argpartition(selected, ranks)[ranks]
    desired = selected[outgoing] + residual * len(chosen)
    # Find the nearest alternatives for each outgoing quantile in a
    # bounded scan. Never allocate a full selected-by-spare matrix.
    k = min(8, len(spare))
    incoming = [np.argpartition(np.abs(available - value), k - 1)[:k] for value in desired]
    return np.repeat(outgoing, k), np.concatenate(incoming)


def _choose(pool, size, stats, scale, rng, *, targeted, jitter=False, tolerance=0.05):
    """Stratify by squared radius, then improve errors via bounded row swaps.

    Optimize only within a class. Each trial is a one-for-one swap, leaving
    quotas unchanged. Recompute actual population variances before accepting.
    """
    if not size:
        return np.empty(0, dtype=int)
    if size == stats.n_samples_seen_:
        return np.arange(size)
    chosen = pool.order[(2 * np.arange(size) + 1) * len(pool.order) // (2 * size)]
    if jitter:
        # One independent draw per disjoint energy stratum, without replacement.
        edges = np.arange(size + 1) * len(pool.order) // size
        chosen = pool.order[rng.integers(edges[:-1], edges[1:])]
    expected = stats.var_ / scale
    total = expected.sum()
    if total > 0 and size > 1:
        root = np.sqrt(scale)
        selected = (pool.rows[chosen] - stats.mean_) / root
        mean = selected.mean(axis=0)
        second = np.square(selected).mean(axis=0)
        spare = np.setdiff1d(np.arange(len(pool.rows)), chosen, assume_unique=True)
        # Include the largest selected contributors when replacing outliers.
        influential = np.unique((selected**2).argmax(axis=0))[:128]
        stalled = 0
        for iteration in range(256):
            loss = np.abs(second - mean**2 - expected).sum()
            if loss <= tolerance * total:
                break
            out = rng.integers(size, size=256)
            incoming = rng.integers(len(spare), size=256)
            out[-len(influential) :] = influential
            # Include high-leverage alternatives even for large populations.
            incoming[: pool.tail_size] = np.arange(len(spare) - pool.tail_size, len(spare))
            if targeted and iteration in (0, 1, 2, 3, 7, 15, 31, 63, 127):
                delta = expected - (second - mean**2)
                column = int(np.abs(delta).argmax())
                extra_out, extra_in = _targeted_pairs(pool, chosen, spare, stats, column, delta[column] * scale[column])
                out = np.concatenate([out, extra_out])
                incoming = np.concatenate([incoming, extra_in])
            old = (pool.rows[chosen[out]] - stats.mean_) / root
            new = (pool.rows[spare[incoming]] - stats.mean_) / root
            means = mean + (new - old) / size
            seconds = second + (new**2 - old**2) / size
            losses = np.abs(seconds - means**2 - expected).sum(axis=1)
            best = losses.argmin()
            if losses[best] < loss:
                i, j = out[best], incoming[best]
                chosen[i], spare[j] = spare[j], chosen[i]
                mean, second = means[best], seconds[best]
                stalled = 0
            else:
                stalled += 1
                if stalled == 12:
                    break
    return chosen


def _verify(pool, chosen, stats, scale, columns, *, tolerance=0.05):
    """Check selected rows in output order, independent of approximate swap updates."""
    if not len(chosen):
        return dict(relative_error=None, passed=False, reason="class absent from quota")
    if len(chosen) == stats.n_samples_seen_:
        return dict(relative_error=0.0, passed=True)
    sample = StandardScaler()
    _update(sample, pool.rows[chosen])
    expected = stats.var_ / scale
    assert sample.var_ is not None
    observed = sample.var_ / scale
    difference = np.abs(observed - expected)
    total = expected.sum()
    loss = difference.sum()
    shift = float(np.linalg.norm((sample.mean_ - stats.mean_) / np.sqrt(scale)))
    if loss == 0:
        return dict(relative_error=0.0, passed=True, mean_shift=shift)
    error = float(loss / total) if total > 0 else None
    if error is not None and not np.isfinite(error):
        error = None
    i = int(difference.argmax())
    result = dict(
        mean_shift=shift,
        relative_error=error,
        passed=error is not None and error <= tolerance,
        limiting_feature=str(columns[i]),
        limiting_index=i,
        limiting_error_share=float(difference[i] / loss),
        top_errors=[
            dict(
                feature=str(columns[j]),
                error_share=float(difference[j] / loss),
                expected=float(expected[j]),
                observed=float(observed[j]),
            )
            for j in np.argsort(-difference, kind="stable")[:5]
            if difference[j] > 0
        ],
    )
    if not result["passed"]:
        result["reason"] = "nonconstant class needs multiple rows" if len(chosen) == 1 else "variance outside tolerance"
    return result


def _constrained(counts, floors, target):
    """Freeze underrepresented classes and reapportion seats among the rest."""
    remaining = dict(counts)
    fixed: dict = {}
    while remaining:
        quotas = _quotas(remaining, target - sum(fixed.values()))
        deficient = [k for k in remaining if quotas[k] < floors[k]]
        if not deficient:
            return {**fixed, **quotas}
        for k in deficient:
            fixed[k] = floors[k]
            del remaining[k]
    return fixed


def _rank(attempt):
    errors = [c["relative_error"] for c in attempt["classes"]]
    return (
        max((float("inf") if e is None else e for e in errors)),
        attempt["total_variation"],
        attempt["size"],
    )


def _measure(record, counts, picks, checks):
    n = sum(counts.values())
    size = sum(map(len, picks.values()))
    proportional = _quotas(counts, size)
    method = "proportional" if all(len(picks[k]) == proportional[k] for k in counts) else "constrained"
    classes = []
    for k, check in zip(counts, checks):
        share = len(picks[k]) / size
        classes.append(
            dict(
                check,
                quota=len(picks[k]),
                population_share=counts[k] / n,
                sample_share=share,
                share_deviation=share - counts[k] / n,
            )
        )
    attempt = dict(
        size=size,
        classes=classes,
        allocation=method,
        total_variation=sum(abs(c["share_deviation"]) for c in classes) / 2,
    )
    record["attempts"].append(attempt)
    passed = all(c["passed"] for c in classes)
    if passed or "best_candidate" not in record or _rank(attempt) < _rank(record["best_candidate"]):
        record.update(best_candidate=attempt, allocation=method)
    return passed


def _search(counts, pools, reserves, stats, scale, columns, target, limit, seed, record):
    """Probe classes independently. Re-test each actual, integer global allocation."""
    n = sum(counts.values())
    tolerance = variance_tolerance(record.get("tsne_variability_percent", 95))
    cache: dict = {key: {} for key in counts}
    seeds = {key: int(v) for key, v in zip(counts, np.random.default_rng(seed).bit_generator.random_raw(len(counts)))}

    refined = set()

    def trial(key, size, refine=False):
        refine = refine and (key, size) not in refined
        if refine:
            refined.add((key, size))
        if size not in cache[key] or (refine and not cache[key][size][1]["passed"]):
            pool = pools[key]
            # Quantile swaps and seeded random swaps can settle in different
            # local minima. Retain the better measured result for each quota.
            best_score = (np.inf, np.inf)
            for variant in range(4 if refine else 2):
                targeted = variant != 1
                rng = np.random.default_rng([seeds[key], size] + ([variant] if variant >= 2 else []))
                indices = _choose(
                    pool, size, stats[key], scale, rng, targeted=targeted, jitter=variant >= 2, tolerance=tolerance
                )
                indices = indices[np.argsort(pool.positions[indices])]
                check = _verify(pool, indices, stats[key], scale, columns, tolerance=tolerance)
                error = check["relative_error"]
                score = (error if error is not None else np.inf, check.get("mean_shift", 0.0))
                if variant == 0 or score < best_score:
                    chosen, result = indices, check
                    best_score = score
                if check["passed"] or size <= 1:
                    break
            label = None if key is None else str(key)
            cache[key][size] = (chosen, dict(label=label, population=counts[key], selected=size, **result))
        return cache[key][size]

    targets = [] if record["quota_infeasible"] else [target]
    while targets and targets[-1] < limit:
        targets.append(min(2 * targets[-1], limit))
    ladder = [_quotas(counts, size) for size in targets]
    record["class_search"] = []
    proposal = target
    for key, count in counts.items():
        sizes = sorted({quota[key] for quota in ladder})
        first_pass = None
        for size in sizes:
            _, check = trial(key, size)
            if check["passed"]:
                first_pass = size
                break
            if size and "limiting_feature" in check and size < sizes[-1]:
                index = check["limiting_index"]
                variance = stats[key].var_[index]
                if variance > 0:
                    period = 1 + pools[key].peak[index] / variance
                    if np.isfinite(period) and period >= 2:
                        aligned = int(round((int(size // period) + 1) * period))
                        if size < aligned < min(2 * size, sizes[-1]) and trial(key, aligned)[1]["passed"]:
                            first_pass = aligned
                            break
        record["class_search"].append(
            dict(label=None if key is None else str(key), tested=sorted(cache[key]), first_passing_size=first_pass)
        )
        if first_pass is not None and first_pass > sizes[0]:
            proposal = max(proposal, (first_pass * n + count // 2) // count)

    # A nearly qualified class may need only a small increase rather than
    # doubling. Interpolate within the first failed bracket using observed
    # errors. These are extra probes, never a substitute for testing the cap.
    extra = set()
    for left, right in zip(targets, targets[1:]):
        allocation = _quotas(counts, left)
        checks = [cache[k].get(q) for k, q in allocation.items()]
        if any(c is None for c in checks):
            break
        errors = [c[1]["relative_error"] for c in checks if c is not None]
        if all(e is not None for e in errors) and tolerance < max(errors) < 2 * tolerance:
            increase = int(np.ceil(left * (max(errors) / tolerance - 1)))
            if left + increase < right:
                extra.add(left + increase)
                break
    for size in sorted(set(targets + [min(proposal, limit)]) | extra) if targets else []:
        print(f"[t-SNE] candidate={size}/{n} limit={limit}", flush=True)
        picks = {}
        classes: list[dict] = []

        for key, quota in _quotas(counts, size).items():
            picks[key], check = trial(key, quota)
            classes.append(check)
            error = check["relative_error"]
            score = f"{100 * (1 - error):.6f}%" if error is not None else "unavailable"
            print(
                f"[t-SNE] class={check['label']!r} rows={quota}/{counts[key]} variance_agreement={score} "
                f"pass={check['passed']} limiting_feature={check.get('limiting_feature')!r}",
                flush=True,
            )
        if _measure(record, counts, picks, classes):
            return picks

    # Start again at the requested size. Grow only failing floors, keeping
    # successful classes near their population shares. A final round at the
    # cap also tries independent stratified starts for majority failures.
    for k, pool in reserves.items():
        pool.prepare(np.random.default_rng(seeds[k]), stats[k].mean_, scale)
        pools[k] = pool
        cache[k].clear()
    capacity = {k: min(counts[k], len(pools[k].order)) for k in counts}
    record["floor_probes"] = []
    start = max(record["coverage_bound"], min(limit, record["search_start"]))
    for size in sorted({start, limit}):
        floors = {k: b["minimum_rows"] for k, b in zip(counts, record["quota_bounds"])}
        for step in range(9):
            quotas = _constrained(counts, floors, size)
            if any(q > capacity[k] for k, q in quotas.items()):
                break
            checks = []
            picks = {}
            for k in counts:
                picks[k], check = trial(k, quotas[k], True)
                checks.append(check)
            print(f"[t-SNE] adaptive candidate={size} round={step} limit={limit}", flush=True)
            if _measure(record, counts, picks, checks):
                return picks
            failing = [k for k, c in zip(counts, checks) if not c["passed"] and quotas[k] < capacity[k]]
            if not failing or len(counts) == 1:
                break
            failing.sort(key=lambda k: cache[k][quotas[k]][1]["relative_error"] or np.inf, reverse=True)
            free = size - sum(floors.values())
            changed = False
            for k in failing:
                # Double coverage, or census when only a small remainder
                # would be left. Preserve every other class minimum.
                q = quotas[k]
                goal = counts[k] if counts[k] <= 3 * q else 2 * q
                feature = cache[k][q][1].get("limiting_index")
                if feature is not None and stats[k].var_[feature] > 0:
                    period = 1 + pools[k].peak[feature] / stats[k].var_[feature]
                    if np.isfinite(period) and period >= 2:
                        aligned = round((int(q // period) + 1) * period)
                        if q < aligned <= capacity[k]:
                            goal = aligned
                # Before displacing other classes, try the total that would
                # fund this floor at population prevalence. If that exceeds
                # the tier, grow for large distortions (> one conservative
                # binomial count standard deviation, sqrt(size)/2).
                goal = min(capacity[k], goal)
                # A feature period can be much larger than the additional
                # coverage needed. Probe smaller increments before making a
                # large transfer. The proposal itself remains a fallback.
                if goal - q > np.sqrt(size) / 2:
                    for probe in sorted({q + 1, q + max(1, q // 2), 2 * q}):
                        if probe >= goal:
                            break
                        _, check = trial(k, probe, True)
                        record["floor_probes"].append(check)
                        if check["passed"]:
                            goal = probe
                            break
                proportional_size = (goal * n + counts[k] // 2) // counts[k]
                if proportional_size <= limit or goal - q > np.sqrt(size) / 2:
                    expanded = min(limit, max(size, proportional_size))
                    free += expanded - size
                    size = expanded
                new = min(goal, floors[k] + free)
                if new > q:
                    free -= new - floors[k]
                    floors[k] = new
                    changed = True
            if not changed:
                break
    return None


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
    percent = record.setdefault("tsne_variability_percent", 95)
    variance_tolerance(percent)
    if initial < 1 or max_rows < 1:
        raise ValueError("t-SNE sample sizes must be positive")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Deterministic sampling requires a nonnegative integer seed")
    seed = int(seed)
    record.update(
        attempts=[],
        algorithm="adaptive-v2",
        selected=0,
        population=0,
        seed=seed,
        selection="class quota probes, stratified squared radius and feature quantile variance swaps",
    )
    first = (hashlib.sha256(), hashlib.sha256())
    second = (hashlib.sha256(), hashlib.sha256())
    overall = StandardScaler()
    stats: dict[object, StandardScaler] = {}
    columns = None
    print("[t-SNE] Streaming population moments", flush=True)
    for frame, labels in _fixed_batches(batches):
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
    target = min(limit, max(initial, len(stats)))
    lower = _quota_bounds(counts, stats, limit, record)
    coverage = sum(b["minimum_rows"] for b in record["quota_bounds"])
    record.update(coverage_bound=coverage, search_start=target)
    if lower > limit:
        _reject_quotas(counts, target, limit, record)
        if coverage > limit:
            record["reason"] = (
                f"{target_label(percent)} requires minimum class coverage of {coverage} rows, limit={limit}"
            )
            return None, None
        record.pop("reason")
    target = max(target, lower)
    random_rows = random.Random(seed)
    rng = np.random.default_rng(seed)
    pools = {k: _Pool(count, (count * limit + n - 1) // n, len(columns), random_rows) for k, count in counts.items()}
    # Reserve at most one additional tier across all minority classes.
    # Keep the original random draws for the proportional fast path.
    reserves = {}
    for k, count in counts.items():
        if len(pools[k].rows) < min(count, limit // len(counts)):
            quota = min(count, limit // len(counts))
            reserves[k] = _Pool(count, (quota + 2) // 3, len(columns), random_rows)
    print(f"[t-SNE] Streaming candidates population={n} limit={limit}", flush=True)
    offset = 0
    for frame, labels in _fixed_batches(batches):
        if frame.empty:
            continue
        if not columns.equals(frame.columns) or labeled != (labels is not None):
            raise ValueError("Inconsistent t-SNE schema")
        values = _fingerprint(frame, labels, *second)
        for key, rows in _groups(frame, labels).items():
            if key not in pools:
                raise ValueError("Population changed between t-SNE passes")
            pools[key].add(values[rows], rows + offset, stats[key], scale)
            if key in reserves:
                reserves[key].add(values[rows], rows + offset, stats[key], scale)
        offset += len(frame)
    if any(a.digest() != b.digest() for a, b in zip(first, second)):
        raise ValueError("Population changed between t-SNE passes")
    for key, pool in pools.items():
        if pool.seen != counts[key]:
            raise ValueError("Population changed between t-SNE passes")
        pool.prepare(rng, stats[key].mean_, scale)

    picks = _search(counts, pools, reserves, stats, scale, columns.map(str), target, limit, seed, record)
    if picks is None:
        record["reason"] = f"No tested sample met {target_label(percent)} for every class within the row limit"
        return None, None
    target = sum(map(len, picks.values()))
    if target > limit or set(picks) != set(counts) or not all(map(len, picks.values())):
        raise RuntimeError("Invalid sample coverage")
    positions = np.concatenate([pools[k].positions[idx] for k, idx in picks.items()])
    order = np.argsort(positions)
    if np.any(np.diff(positions[order]) <= 0):
        raise RuntimeError("Duplicate cleaned row in t-SNE sample")
    record["positions_zlib_base64"] = base64.b64encode(
        zlib.compress(positions[order].astype("<i8", copy=False), 1)
    ).decode("ascii")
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
