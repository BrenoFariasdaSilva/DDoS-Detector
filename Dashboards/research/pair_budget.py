"""Bound exact pair enumeration by cohort rather than report size."""

from collections import Counter

from utils.stacking import statistics_analysis as stats

MAX_CANDIDATE_PAIRS = 10_000


def bounded_pairs(rows, dimension, *, limit=MAX_CANDIDATE_PAIRS):
    """Return exact pairs or None if the conservative enumeration budget is exceeded."""
    counts = Counter(
        key for row in rows if (key := stats.factor_key(row, dimension)) is not None
    )
    if sum(count * (count - 1) // 2 for count in counts.values()) > limit:
        return None
    return stats.matched_pairs(rows, dimension)
