"""Check real projection inputs and outputs against independently reconstructed CSV rows."""

import base64
import hashlib
import json
import zlib

import numpy as np
import pandas as pd
import pytest

import dataset_descriptor as d
from Scripts.descriptor_benchmark import benchmark


@pytest.mark.parametrize("case", ["balanced", "rare", "limiting", "tails"])
def test_real_paired_views_match_accepted_rows(case, tmp_path, monkeypatch):
    inputs = {}
    outputs = {}
    rendered = {}
    fit = d.initialize_and_fit_tsne

    def observe_fit(x, **kwargs):
        dimension = kwargs["n_components"]
        inputs[dimension] = x.copy()
        embedded = fit(x, **kwargs)
        outputs[dimension] = embedded.copy()
        return embedded

    def observe_render(render):
        def save(embedding, labels, output_path, title):
            assert ('prevalence' in title) == (case != 'balanced')
            dimension = embedding.shape[1]
            np.testing.assert_array_equal(embedding, outputs[dimension])
            assert np.isfinite(embedding).all()
            rendered[dimension] = labels.copy()
            return render(embedding, labels, output_path, title)

        return save

    monkeypatch.setattr(d, "initialize_and_fit_tsne", observe_fit)
    monkeypatch.setattr(d, "save_tsne_plot", observe_render(d.save_tsne_plot))
    monkeypatch.setattr(d, "save_tsne_3d_plot", observe_render(d.save_tsne_3d_plot))
    result = benchmark(case, tmp_path)
    assert result["plots"] == 2 and result["rows_checked"]
    assert result["agreement"] >= 0.95
    assert 0 < result["selected"] <= 320
    assert result["scans"] == 3
    if case == "rare":
        assert [result["coverage"][k] for k in "cd"] == [2, 1]
    if case == "limiting":
        assert result["coverage"]["signal"] > 9
    folder = tmp_path / "Data_Separability"
    record = json.loads((folder / f"TSNE_sampling_{case}.json").read_bytes())
    assert record["chunk_rows"] < result["population"]
    assert record["workspace_bytes"] <= 256 * 2**20
    rows = np.frombuffer(zlib.decompress(base64.b64decode(record["positions_zlib_base64"])), dtype="<i8")
    original = pd.read_csv(tmp_path / f"{case}.csv").iloc[rows]
    x = original.drop(columns="Label").to_numpy()
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    for dimension in (2, 3):
        np.testing.assert_allclose(inputs[dimension], (x - x.mean(axis=0)) / scale, atol=1e-12)
        np.testing.assert_array_equal(rendered[dimension], original.Label)
        path = folder / f"TSNE_{dimension}D_{case}.png"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["plot_sha256"][path.name]


def test_impossible_single_spike_never_publishes(tmp_path):
    result = benchmark("impossible", tmp_path)
    assert result["plots"] == result["selected"] == result["passed"] == 0
    assert result["agreement"] == 0 and result["reason"]
    assert result["attempts"] > 0 and result["scans"] == 3


@pytest.mark.parametrize("seed", [0, 2, 9])
def test_large_feature_period_does_not_force_avoidable_share_drift(seed):
    from Scripts.descriptor_benchmark import fixture, verify_rows
    from utils.descriptor_sampling import sample_stream

    frame = fixture("tails")
    audit: dict = {}
    sample, labels = sample_stream(lambda: [(frame.drop(columns="Label"), frame.Label)], 128, seed, audit, 320)
    verify_rows(frame, audit, sample, labels)
    # The previous jump to 82/320 produced 0.242 total variation. Require
    # better fidelity than a full 11-row census of the rare class at 128.
    assert audit["floor_probes"]
    assert audit["best_candidate"]["total_variation"] < 11 / 128
