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


def test_proven_empty_input_does_not_remove_other_classes_or_predictors(inputs):
    paths, config, renders = inputs
    empty = paths[0] / "0.csv"
    empty.write_text("different,Label\n,Discarded\ninf,Other\n")
    records = run_group("group", paths, config, descriptor)
    assert len(records) == 2
    assert renders == [{"Benign": 40, "Attack": 60}, {"Normal": 40, "A": 20, "B": 40}]
    for path in records:
        row = json.loads(path.read_text())
        assert row["selected"] == row["population"] == 100
        assert row["features"] == ["x"]
        assert len(row["inputs"]) == 3
        assert row["excluded_empty_inputs"][str(empty.resolve())]["clean_rows"] == 0
    assert run_group("group", paths, config, descriptor) == records
    assert len(renders) == 2
    empty.write_text("different,Label\n1,New\n")
    run_group("group", paths, config, descriptor)
    assert "No common numeric" in _read(paths[0], "binary")["reason"]
    assert not list(paths[0].rglob("*.png"))


def test_binary_only_retires_old_multiclass_without_attempt(inputs, monkeypatch):
    paths, config, renders = inputs
    run_group("group", paths, config, descriptor)
    csv = paths[1] / "b.csv"
    csv.write_text(csv.read_text().replace("B,", "A,"))
    original = descriptor.generate_tsne_plot

    def check(logical, **kwargs):
        assert logical.stem.endswith("_binary")
        return original(logical, **kwargs)

    monkeypatch.setattr(descriptor, "generate_tsne_plot", check)
    records = run_group("group", paths, config, descriptor)
    assert len(records) == 2
    assert len(renders) == 3
    skipped = _read(paths[0], "multiclass")
    assert skipped["status"] == "skipped" and skipped["attempts"] == []
    assert "three observed" in skipped["reason"]
    assert len(list(paths[0].rglob("*_multiclass.png.previous"))) == 2
    assert not list(paths[0].rglob("*_multiclass.png"))


def test_zero_rows_cannot_hide_unresolved_target(inputs):
    paths, config, renders = inputs
    empty = paths[0] / "0.csv"
    empty.write_text("different,unknown\n,A\n")
    run_group("group", paths, config, descriptor)
    assert "Missing target" in _read(paths[0], "binary")["reason"]
    assert not renders
    empty.write_text("different,Label\n,A\n")
    run_group("group", [empty], config, descriptor)
    record = _read(paths[0], "binary")
    assert record["population"] == 0 and record["selected"] == 0
    assert "No cleaned rows" in record["reason"]
    assert not renders


def test_malformed_completed_metadata_is_a_cache_miss(inputs):
    from utils.descriptor_groups import _reusable

    paths, config, _ = inputs
    records = run_group("group", paths, config, descriptor)

    class BadCheckpoint:
        metadata = records[0]

        def load(self):
            return {"t-SNE Status": "completed", "t-SNE Samples": 100}, []

    row = json.loads(records[0].read_text())
    row["attempts"] = []
    records[0].write_text(json.dumps(row))
    assert not _reusable(BadCheckpoint(), 100, False)


@pytest.mark.parametrize("configured", [False, True])
def test_ugr_binary_requires_positive_evidence_even_with_benign_labels(inputs, configured):
    paths, config, renders = inputs
    for csv in (paths[2], paths[1] / "b.csv"):
        csv.write_text(
            csv.read_text().replace("Normal", "background").replace(",A,", ",blacklist,").replace("\nB,", "\nba,")
        )
    if configured:
        config["dataset_descriptor"]["benign_labels"] = {"UGR-16": ["background"]}
    run_group("UGR-16", paths, config, descriptor)
    record = _read(paths[0], "binary")
    assert record["outcome"] == "unavailable"
    assert record["class_mapping"] == {}
    assert record["observed_classes"] == ["ba", "background", "blacklist"]
    assert "ground truth" in record["reason"]
    assert renders == [{"background": 40, "blacklist": 20, "ba": 40}]


@pytest.mark.parametrize("reuse", [False, True])
def test_multiclass_failure_keeps_verified_binary_decision(inputs, monkeypatch, reuse):
    from utils.descriptor_summary import SamplingSummary

    paths, config, _ = inputs
    if reuse:
        run_group("group", paths, config, descriptor)
        next(paths[0].rglob("*_multiclass.png")).write_bytes(b"invalid")
    original = descriptor.generate_tsne_plot
    summary = SamplingSummary(paths[0].parent / "summary.csv")

    def interrupt(logical, **kwargs):
        if logical.stem.endswith("_multiclass"):
            assert pd.read_csv(summary.path)["mode"].tolist() == ["binary"]
            raise RuntimeError("second mode")
        return original(logical, **kwargs)

    monkeypatch.setattr(descriptor, "generate_tsne_plot", interrupt)
    with pytest.raises(RuntimeError, match="second mode"):
        with summary.track_failure("group", "pooled", "pooled") as decision:
            run_group("group", paths, config, descriptor, decision=decision)
    inventory = pd.read_csv(summary.path).set_index("mode")
    assert inventory.outcome.to_dict() == {"binary": "reused" if reuse else "generated", "multiclass": "failed"}
    assert inventory.loc["multiclass", "reason"] == "RuntimeError"
    assert len(inventory) == 2
