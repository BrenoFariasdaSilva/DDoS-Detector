"""Versioned, bounded-memory nested selection by stable candidate priority."""

from fractions import Fraction

import numpy as np

from utils.stacking.augmentation_selection import _bounded_apportionment


def candidate_class_counts(labels: np.ndarray, classes: list[int], block_rows: int = 65536) -> dict[int, int]:
    """Count usable candidates without materializing full per-class index arrays."""
    counts = dict.fromkeys(classes, 0)
    for start in range(0, len(labels), block_rows):
        keys, frequencies = np.unique(labels[start : start + block_rows], return_counts=True)
        for key, frequency in zip(keys, frequencies, strict=True):
            if int(key) in counts:
                counts[int(key)] += int(frequency)
    return counts


def proportional_quotas(
    original: dict[int, int], available: dict[int, int], ratio: float
) -> tuple[dict[int, int], Fraction]:
    """Use house-monotone priorities under the legacy common-ratio supply ceiling."""
    total = sum(original.values())
    effective = min(
        Fraction(str(ratio)), *(Fraction(available[key], count) for key, count in original.items() if count)
    )
    quotas = _bounded_apportionment(
        {key: Fraction(count) for key, count in original.items()},
        available,
        round(effective * total),
    )
    return quotas, effective


def _candidate_priority(rows: np.ndarray, seed: int) -> np.ndarray:
    """Apply the bijective SplitMix64 finalizer so distinct rows never tie."""
    priority: np.ndarray = rows.astype(np.uint64) + np.uint64(seed % (1 << 64))
    priority = (priority ^ (priority >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    priority = (priority ^ (priority >> 27)) * np.uint64(0x94D049BB133111EB)
    return priority ^ (priority >> 31)


def _retain_best(parts: list[np.ndarray], quota: int, seed: int) -> np.ndarray:
    rows = np.concatenate(parts)
    if len(rows) > quota:
        best = np.argpartition(_candidate_priority(rows, seed), quota - 1)[:quota]
        rows = rows[best]
    return rows


def select_nested_positions(
    labels: np.ndarray, quotas: dict[int, int], seed: int, block_rows: int = 65536
) -> np.ndarray:
    """Select each class's priority prefix while retaining one block and O(selected) positions."""
    classes = {key: value for key, value in sorted(quotas.items()) if value > 0}
    pending: dict[int, list[np.ndarray]] = {key: [] for key in classes}
    sizes = dict.fromkeys(classes, 0)
    for start in range(0, len(labels), block_rows):
        block = labels[start : start + block_rows]
        for key, quota in classes.items():
            hits = np.flatnonzero(block == key) + start
            if not len(hits):
                continue
            pending[key].append(hits)
            sizes[key] += len(hits)
            if sizes[key] > 2 * quota:
                pending[key] = [_retain_best(pending[key], quota, seed)]
                sizes[key] = quota
    selected = [np.sort(_retain_best(pending[key], quota, seed)) for key, quota in classes.items() if sizes[key] > 0]
    return np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
