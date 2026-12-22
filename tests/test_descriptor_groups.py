"""Pooled descriptor projection tests. Stub only expensive embedding and plotting."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

import dataset_descriptor as descriptor
from utils.descriptor_groups import run_group


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    pd.DataFrame(
        {" x ": range(50), "Label": ["Normal"] * 30 + ["A"] * 20, "alpha": range(50), "Category": range(50)}
    ).to_csv(left / "a.csv", index=False)
    pd.DataFrame(
        {"Label": ["B"] * 40 + ["Normal"] * 10, "x": range(50), "beta": range(50), "Category": range(50)}
    ).to_csv(right / "b.csv", index=False)
    renders = []

    def render(features, labels, base, directory, *args, **kwargs):
        assert features.shape == (100, 1)
        renders.append(Counter(labels))
        names = tuple(f"TSNE_{dim}D_{base}.png" for dim in (2, 3))
        for name in names:
            Image.new("RGB", (2, 2)).save(Path(directory) / name)
        return names

    monkeypatch.setattr(descriptor, "generate_and_save_tsne_embeddings", render)
    return [left, right, left / "a.csv"], {"dataset_descriptor": {"tsne_max_samples": 100}}, renders


def _read(root, mode):
    return json.loads(next(root.rglob(f"TSNE_sampling_*_{mode}.json")).read_text())


def test_shared_predictors_proportions_and_verified_reuse(inputs):
    paths, config, renders = inputs
    run_group("group", paths, config, descriptor)
    assert renders == [{"Benign": 40, "Attack": 60}, {"Normal": 40, "A": 20, "B": 40}]
    assert len(list(paths[0].rglob("*.png"))) == 4
    for mode in ("binary", "multiclass"):
        record = _read(paths[0], mode)
        assert record["features"] == ["x"]
        assert record["selected"] == record["population"] == 100
        assert len(record["inputs"]) == 2

    config["dataset_descriptor"].update(tsne_max_samples=120, retry_skipped=True)
    run_group("group", paths, config, descriptor)
    assert len(renders) == 2
    next(paths[0].rglob("*_binary.png")).write_bytes(b"damaged")
    run_group("group", paths, config, descriptor)
    assert renders[2:] == [renders[0]]
    assert _read(paths[0], "binary")["tsne_max_samples"] == 120


def test_no_implicit_binary_for_unrecognized_labels(inputs):
    paths, config, renders = inputs
    for path in [paths[2], paths[1] / "b.csv"]:
        path.write_text(path.read_text().replace("Normal", "000"))
    run_group("group", paths, config, descriptor)
    assert renders == [{"000": 40, "A": 20, "B": 40}]
    assert "benign_labels" in _read(paths[0], "binary")["reason"]
    config["dataset_descriptor"]["benign_labels"] = {"group": ["000"]}
    run_group("group", paths, config, descriptor)
    assert renders[1] == {"Benign": 40, "Attack": 60}
    config["dataset_descriptor"]["benign_labels"]["group"] = ["unknown"]
    run_group("group", paths, config, descriptor)
    assert not list(paths[0].rglob("*_binary.png"))
    assert _read(paths[0], "binary")["status"] == "skipped"


@pytest.mark.parametrize("old,new,reason", [("Label", "other", "Missing target"), (",x,", ",z,", "No common numeric")])
def test_no_partial_population(inputs, old, new, reason):
    paths, config, renders = inputs
    file = paths[1] / "b.csv"
    file.write_text(file.read_text().replace(old, new).replace("Category", "other2"))
    run_group("group", paths, config, descriptor)
    assert not renders
    assert reason in _read(paths[0], "binary")["reason"]
    assert reason in _read(paths[0], "multiclass")["reason"]


def test_missing_root_and_directory_guard(inputs):
    paths, config, renders = inputs
    run_group("group", [*paths, paths[0] / "missing"], config, descriptor)
    assert not renders
    assert not list(paths[0].rglob("*.json"))
    config["paths"] = {"data_separability_subdir": "../outside"}
    with pytest.raises(ValueError, match="escapes"):
        run_group("group", paths, config, descriptor)


def test_incomplete_reports_retire_previous_group_artifacts(inputs):
    paths, config, renders = inputs
    run_group("group", paths, config, descriptor)
    run_group("group", paths, config, descriptor, complete=False)
    assert len(renders) == 2
    assert not list(paths[0].rglob("*.png"))
    assert not list(paths[0].rglob("TSNE_sampling_*.json"))
    assert len(list(paths[0].rglob("*.previous"))) == 6


def test_retry_after_transient_memory_pressure(inputs, monkeypatch):
    paths, config, renders = inputs
    config["dataset_descriptor"]["tsne_max_samples"] = 500

    def denied(budget, limit, width):
        assert limit == 100
        raise MemoryError("transient pressure")

    with monkeypatch.context() as patch:
        patch.setattr(descriptor, "_check_sample_budget", denied)
        run_group("group", paths, config, descriptor)
        assert not renders
        assert _read(paths[0], "binary")["reason"] == "transient pressure"
    run_group("group", paths, config, descriptor)
    assert len(renders) == 2
