"""Sparse Euclidean neighbor graphs for large descriptor t-SNE projections."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def _leaves(values, cutoff, rng):
    """Split by seeded random hyperplanes through local medians, even on ties."""
    pending = [rng.permutation(len(values)).astype(np.int32)]
    leaves = []
    while pending:
        rows = pending.pop()
        if len(rows) <= cutoff:
            leaves.append(rows)
            continue
        direction = rng.standard_normal(values.shape[1])
        projection = np.einsum("ij,j->i", values[rows], direction)
        mid = len(rows) // 2
        partitioned = rows[np.argpartition(projection, mid)]
        pending.extend((partitioned[mid:], partitioned[:mid]))
    return leaves


def _refine(values, indices, distances):
    """Re-score neighbors of the closest candidates against a frozen graph."""
    neighbors = indices[:, 1:].copy()
    k = neighbors.shape[1]
    for row, first in enumerate(neighbors):
        near = first[np.argsort(distances[row, 1:], kind="stable")[:16]]
        candidates = np.unique(np.concatenate([first, neighbors[near].ravel()]))
        candidates = candidates[candidates != row]
        costs = cdist(values[row : row + 1], values[candidates])[0]
        best = np.argpartition(costs, k - 1)[:k]
        indices[row, 1:] = candidates[best]
        distances[row, 1:] = costs[best]


def _audit(values, distances, rng):
    """Estimate tie-aware recall on a deterministic sample of query rows."""
    n, width = distances.shape
    scores = []
    for row in rng.choice(n, size=min(n, 32), replace=False):
        exact = cdist(values[row : row + 1], values)[0]
        radius = np.partition(exact, width - 1)[width - 1]
        scores.append(np.mean(distances[row, 1:] <= radius))
    print(
        f"[t-SNE] approximate neighbors k={width - 1} queries={len(scores)} tie_aware_recall={np.mean(scores):.6f}",
        flush=True,
    )


def build_graph(X, perplexity, jobs, seed):
    """Reuse one approximate neighbor search for 2D and 3D Barnes-Hut t-SNE.

    Each tree scores all pairs within bounded leaves in the original feature
    space. Keep the closest distinct candidates seen across trees, including
    explicit zero-distance duplicates. At fixed perplexity the graph takes
    O(n) space and the balanced tree searches take O(n log n) time.
    """
    values = np.asarray(X, dtype=np.float64, order="C")
    n = len(values)
    if values.ndim != 2 or not np.isfinite(values).all() or not 0 < perplexity < n or jobs < 1:
        raise ValueError("Expected finite 2D features, positive jobs and 0 < perplexity < sample size")
    # sklearn requests this many neighbors and excludes the query point itself.
    k = min(n - 1, int(3 * perplexity + 1))
    if k > 256:
        raise ValueError("Large descriptor graph supports up to 256 neighbors per row")
    cutoff = max(128, 4 * (k + 1))
    indices: np.ndarray = np.zeros((n, k + 1), dtype=np.int32)
    distances = np.full((n, k + 1), np.inf)
    indices[:, 0] = np.arange(n)
    distances[:, 0] = 0
    rng = np.random.default_rng(seed)
    membership: np.ndarray = np.empty(n, dtype=np.int32)

    def update(rows):
        # All leaves in a round are disjoint. Remove previous neighbors
        # belonging to this leaf because cdist scores them again below.
        old = indices[rows, 1:]
        retained = distances[rows, 1:]
        retained[membership[old] == membership[rows[0]]] = np.inf
        points = values[rows]
        scores = cdist(points, points)
        np.fill_diagonal(scores, np.inf)
        candidates = np.concatenate((old, np.broadcast_to(rows, scores.shape)), axis=1)
        costs = np.concatenate((retained, scores), axis=1)
        best = np.argpartition(costs, k - 1, axis=1)[:, :k]
        indices[rows, 1:] = np.take_along_axis(candidates, best, axis=1)
        distances[rows, 1:] = np.take_along_axis(costs, best, axis=1)

    with ThreadPoolExecutor(max_workers=min(jobs, 4)) as workers:
        for _ in range(1 if n <= cutoff else 12):
            leaves = _leaves(values, cutoff, rng)
            for number, rows in enumerate(leaves):
                membership[rows] = number
            list(workers.map(update, leaves))

    if n > cutoff and values.shape[1] > 5:
        _refine(values, indices, distances)
    _audit(values, distances, rng)
    # Sparse precomputed distances are ordered by value, not column index.
    # Keep self first even when another point has identical coordinates.
    for start in range(0, n, 4096):
        batch = slice(start, start + 4096)
        order = np.lexsort((indices[batch, 1:], distances[batch, 1:]))
        indices[batch, 1:] = np.take_along_axis(indices[batch, 1:], order, axis=1)
        distances[batch, 1:] = np.take_along_axis(distances[batch, 1:], order, axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite neighbor distances")
    offsets: np.ndarray = np.arange(n + 1, dtype=np.int64) * (k + 1)
    return csr_matrix((distances.ravel(), indices.ravel(), offsets), shape=(n, n))
