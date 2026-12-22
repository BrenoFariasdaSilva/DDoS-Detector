"""Regression coverage for the descriptor's shared sparse t-SNE graph."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from utils.descriptor_neighbors import build_graph


def test_neighbors_keep_distinct_duplicates_and_both_projections():
    rng = np.random.default_rng(57)
    values = np.repeat(rng.normal(size=(40, 5)), 4, axis=0)
    graph = build_graph(values, 8, 2, 7)
    assert graph.nnz == len(values) * 26
    before = graph.copy()
    for row in range(len(values)):
        cols = graph.indices[graph.indptr[row] : graph.indptr[row + 1]]
        assert cols[0] == row and len(set(cols)) == 26
        assert set(cols[:4]) == set(range(row // 4 * 4, row // 4 * 4 + 4))
    with threadpool_limits(limits=1):
        for dimensions in (2, 3):
            fit = TSNE(
                n_components=dimensions,
                metric="precomputed",
                init="random",
                perplexity=8,
                method="barnes_hut",
                max_iter=300,
                random_state=7,
            ).fit_transform(graph)
            assert fit.shape == (160, dimensions) and np.isfinite(fit).all()
            np.testing.assert_array_equal(graph.data, before.data)
            np.testing.assert_array_equal(graph.indices, before.indices)


def test_shared_graph_replay_accuracy_and_workspace(monkeypatch):
    from utils import descriptor_neighbors

    rng = np.random.default_rng(4)
    values = rng.normal(size=(2048, 4))
    exact = cdist(values, values)
    nearest = np.argsort(exact, axis=1)[:, 1:33]

    def bounded(left, right):
        assert len(left) == 1 or (len(left) <= 128 and len(right) <= 128)
        return cdist(left, right)

    monkeypatch.setattr(descriptor_neighbors, "cdist", bounded)
    graph = build_graph(values, 10, 1, 99)
    repeated = build_graph(values, 10, 3, 99)
    np.testing.assert_array_equal(graph.indices, repeated.indices)
    np.testing.assert_array_equal(graph.data, repeated.data)
    ids = graph.indices.reshape(len(values), 32)
    distances = graph.data.reshape(len(values), 32)
    np.testing.assert_array_equal(distances, np.take_along_axis(exact, ids, axis=1))
    assert (np.diff(distances, axis=1) >= 0).all()
    recall = np.mean([len(set(row[1:]) & set(ref[:31])) / 31 for row, ref in zip(ids, nearest)])
    assert recall > 0.95


def test_high_dimensional_refinement(capsys):
    values = np.random.default_rng(9).normal(size=(1024, 20))
    graph = build_graph(values, 10, 2, 9)
    ids = graph.indices.reshape(len(values), 32)
    nearest = np.argsort(cdist(values, values), axis=1)[:, 1:32]
    recall = np.mean([len(set(row[1:]) & set(ref)) / 31 for row, ref in zip(ids, nearest)])
    assert recall > 0.92
    assert "tie_aware_recall=" in capsys.readouterr().out


def test_invalid_neighbor_inputs():
    with pytest.raises(ValueError):
        build_graph([[np.nan], [1.0]], 1, 1, 42)
