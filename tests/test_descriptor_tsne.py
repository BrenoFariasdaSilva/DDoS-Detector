"""Verify adaptive sampling against independent population statistics."""

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import dataset_descriptor as descriptor


@pytest.mark.parametrize("initial", [4, 128])
def test_proportional_growth_and_variance(initial):
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(200000, 2)), columns=["x", "y"])
    frame["y"] *= 1e6
    labels = pd.Series(np.repeat(["a", "b"], [150000, 50000]))
    sample, classes = descriptor.downsample_with_class_awareness(frame, labels, initial, 42)
    assert initial <= len(sample) < len(frame)
    if initial == 4:
        assert len(sample) > initial  # One minority row cannot represent nonzero variance.
    assert classes.value_counts().to_dict() == {"a": 3 * len(sample) // 4, "b": len(sample) // 4}
    scale = frame.var(ddof=0)
    for key in labels.unique():
        expected = frame[labels == key].var(ddof=0) / scale
        actual = sample[classes == key].var(ddof=0) / scale
        assert (actual - expected).abs().sum() <= 0.05 * expected.sum()


def test_rare_constant_class_and_duplicate_indices():
    labels = pd.Series([0] * 997 + [1] * 3, index=[0] * 1000)
    frame = pd.DataFrame({"x": labels * 10})
    sample, classes = descriptor.downsample_with_class_awareness(frame, labels, 200, 1)
    assert classes.value_counts().to_dict() == {0: 199, 1: 1}
    assert (sample.x == classes * 10).all()


@pytest.mark.parametrize("unlabeled", [True, False])
def test_outlier_requires_census(unlabeled):
    frame = pd.DataFrame({"x": [0] * 99 + [1000]})
    labels = None if unlabeled else pd.Series(["a"] * 98 + ["b"] * 2)
    sample, classes = descriptor.downsample_with_class_awareness(frame, labels, 8, 42)
    pd.testing.assert_frame_equal(sample, frame)
    if unlabeled:
        assert classes is None
    else:
        assert labels is not None
        pd.testing.assert_series_equal(classes, labels)


def test_input_paths_exclude_numeric_label_and_share_seed(tmp_path):
    frame = pd.DataFrame({"x": np.tile([0, 1], 500), "Label": np.repeat([1, 2], 500)})
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    memory = descriptor.prepare_numeric_dataset_from_df(frame, sample_size=200)
    disk = descriptor.prepare_numeric_dataset(str(path), sample_size=200)
    assert list(memory[0]) == ["x"]
    assert len(memory[0]) < len(frame)
    pd.testing.assert_frame_equal(memory[0], disk[0])
    pd.testing.assert_series_equal(memory[1], disk[1])


def test_small_target_and_constant_features_produce_both_plots(tmp_path, capsys):
    frame = pd.DataFrame(np.ones((64, 3)), columns=list("abc"))
    frame["label"] = np.repeat(["a", "b"], 32)
    names = descriptor.generate_tsne_plot(
        "constant.csv", df=frame, sample_size=4, n_iter=300, output_dir=str(tmp_path), raise_on_failure=True
    )
    assert names == ("TSNE_2D_constant.png", "TSNE_3D_constant.png")
    metadata = json.loads((tmp_path / "TSNE_sampling_constant.json").read_text())
    assert metadata["status"] == "completed" and metadata["plots"] == list(names)
    log = capsys.readouterr().out
    assert "Iteration 50" in log and "KL divergence" in log
    for name in names:
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")


def test_limit_is_tested_and_unqualified_sample_is_never_embedded(tmp_path, monkeypatch, capsys):
    frame = pd.DataFrame({"x": [0] * 3999 + [1000], "Label": ["a"] * 3900 + ["b"] * 100})
    called = []
    monkeypatch.setattr(descriptor, "generate_and_save_tsne_embeddings", lambda *args: called.append(args))
    report: dict[str, Any] = {}
    result = descriptor.generate_tsne_plot(
        "rare.csv",
        df=frame,
        output_dir=tmp_path,
        sample_size=32,
        config={"dataset_descriptor": {"tsne_max_samples": 47}},
        raise_on_failure=True,
        report_info=report,
    )
    assert result == (None, None)
    assert not called and not list(tmp_path.glob("*.png"))
    meta = json.loads((tmp_path / "TSNE_sampling_rare.json").read_text())
    assert meta["status"] == report["t-SNE Status"] == "skipped"
    assert "95%" in report["t-SNE Reason"]
    assert meta["selected"] == 0
    assert [a["size"] for a in meta["attempts"][:2]] == [32, 47]
    assert meta["best_candidate"]["classes"][1]["relative_error"] == 1
    for attempt in meta["attempts"]:
        assert sum(c["selected"] for c in attempt["classes"]) == attempt["size"]
        assert attempt["classes"][1]["relative_error"] == 1
        assert not attempt["classes"][1]["passed"]
    log = capsys.readouterr().out
    assert "candidate=47" in log and "variance_agreement=" in log and "SKIPPED" in log


def test_cap_cannot_drop_rare_class():
    labels = pd.Series(["a"] * 999 + ["b"])
    audit: dict[str, Any] = {"tsne_max_samples": 33}
    result = descriptor.downsample_with_class_awareness(
        pd.DataFrame({"x": [1] * 1000}), labels, 2000, 1, sampling=audit
    )
    assert len(result[0]) == 33
    assert result[1].value_counts().to_dict() == {"a": 32, "b": 1}
    assert audit["allocation"] == "constrained"
    assert audit["attempts"][0]["classes"][1]["selected"] == 0
    assert not audit["attempts"][0]["classes"][1]["passed"]


@pytest.mark.parametrize("percent", [95, 97.5, 100])
def test_exact_limit_custom_label_shared_rows_and_cpu_controls(tmp_path, monkeypatch, capsys, percent):
    source = tmp_path / "file.csv"
    frame = pd.DataFrame({"x": [0] * 300 + [1] * 100, "Outcome": [11] * 300 + [21] * 100})
    frame.to_csv(source, index=False)
    config = {"dataset_descriptor": {"tsne_max_samples": 40, "tsne_jobs": 2, "class_column_name": "outcome"}}
    if percent != 95:
        config["dataset_descriptor"]["tsne_variability_percent"] = percent
    dimensions: list[int] = []
    calls: list[tuple[int, dict[str, Any], np.ndarray]] = []

    class FakeTSNE:
        def __init__(self, max_iter, n_components, **kwargs):
            self.dim = n_components
            dimensions.append(n_components)
            self.max_iter = max_iter
            self.kwargs = kwargs

        def fit_transform(self, X):
            assert X.shape == (40, 1)
            assert np.unique(X, return_counts=True)[1].tolist() == [30, 10]
            assert json.loads((tmp_path / "TSNE_sampling_file.json").read_text())["status"] == "fitting"
            calls.append((self.max_iter, self.kwargs, X.copy()))
            return np.zeros((len(X), self.dim))

    monkeypatch.setattr(descriptor, "TSNE", FakeTSNE)

    def save_plot(embedded, labels, path, title):
        assert f"Per-class variance agreement target: {percent}%" in title
        Path(path).write_bytes(embedded.tobytes())

    monkeypatch.setattr(descriptor, "save_tsne_plot", save_plot)
    monkeypatch.setattr(descriptor, "save_tsne_3d_plot", save_plot)
    descriptor.generate_tsne_plot(source, config=config, output_dir=tmp_path, n_iter=321, raise_on_failure=True)
    meta = json.loads((tmp_path / "TSNE_sampling_file.json").read_text())
    assert meta["tsne_variability_percent"] == percent
    assert meta["selected"] == 40 and meta["label_column"] == "Outcome"
    assert meta["features"] == ["x"] and meta["tsne_max_iter"] == 321
    assert meta["source_sha256"] == descriptor.file_sha256(source)
    assert len(meta["positions_sha256"]) == 64
    assert sorted(dimensions) == [2, 3]
    assert len(calls) == 2
    assert all(it == 321 and kw["n_jobs"] == 2 and kw["verbose"] == 2 for it, kw, _ in calls)
    np.testing.assert_array_equal(calls[0][2], calls[1][2])
    log = capsys.readouterr().out
    assert "selected=40" in log and "fit-2D" in log and "fit-3D" in log


def test_heartbeat_stops_even_on_error(monkeypatch):
    messages = []
    seen = threading.Event()

    def capture(message):
        messages.append(message)
        if "heartbeat" in message:
            seen.set()

    monkeypatch.setattr(descriptor, "emit_progress_record", capture)
    with pytest.raises(ValueError, match="example"):
        with descriptor._descriptor_stage("large.csv", "fit", 0.01):
            assert seen.wait(3)
            raise ValueError("example")
    assert "failed" in messages[-1] and "RSS=" in messages[-1] and "elapsed=" in messages[-1]
    assert not any(t.name == "descriptor-heartbeat" for t in threading.enumerate())


def test_tsne_cli_overrides_yaml(tmp_path, monkeypatch):
    monkeypatch.setattr(descriptor, "set_runtime_process_name", lambda *args, **kwargs: None)
    path = tmp_path / "settings.yaml"
    path.write_text("dataset_descriptor:\n  tsne_max_samples: 8000\n  tsne_jobs: 2\n")
    cli = descriptor.parse_cli_args(
        ["--tsne-max-samples", "4096", "--tsne-max-iter", "500", "--tsne-heartbeat-seconds", "4"]
    )
    options = descriptor._tsne_options(descriptor.get_config(str(path), cli))
    assert options == dict(
        tsne_variability_percent=95, tsne_max_samples=4096, tsne_max_iter=500, tsne_jobs=2, tsne_heartbeat_seconds=4
    )


@pytest.mark.parametrize(
    "key,value",
    [
        *(("tsne_variability_percent", v) for v in (0, -1, 101, True, "95", float("nan"), float("inf"))),
        ("tsne_max_samples", 31),
        ("tsne_jobs", 0),
        ("tsne_jobs", True),
        ("tsne_heartbeat_seconds", -1),
        ("tsne_max_iter", 250),
    ],
)
def test_invalid_tsne_options_rejected(key, value):
    with pytest.raises(ValueError, match=key):
        descriptor._tsne_options({"dataset_descriptor": {key: value}})


def test_skipped_sampling_metadata_is_tracked_in_report_bundle(tmp_path, monkeypatch):
    from PIL import Image

    source = tmp_path / "rare.csv"
    pd.DataFrame({"x": [0] * 3999 + [1000], "Label": ["a"] * 3900 + ["b"] * 100}).to_csv(source, index=False)
    config = descriptor.get_default_config()
    config["dataset_descriptor"]["tsne_max_samples"] = 40
    monkeypatch.setenv(descriptor.SUPERVISED_ENV, "1")
    monkeypatch.setattr(
        descriptor,
        "generate_table_image_from_dataframe",
        lambda frame, path, **kwargs: Image.new("RGB", (2, 2)).save(path),
    )
    assert descriptor.generate_dataset_report(str(source), config=config)
    report = tmp_path / "Dataset_Description" / "_description.csv"
    assert pd.read_csv(report)["t-SNE Status"].tolist() == ["skipped"]
    identity = descriptor._descriptor_report_identity(config, [str(source)], report, None)
    assert descriptor.bundle_completed_matches(report, identity)
    (tmp_path / "Data_Separability" / "TSNE_sampling_rare.json").unlink()
    assert not descriptor.bundle_completed_matches(report, identity)


def test_missing_custom_label_skips_instead_of_using_overall_variance(tmp_path):
    frame = pd.DataFrame({"x": range(100), "Label": [1, 2] * 50})
    result = descriptor.generate_tsne_plot(
        "missing.csv",
        df=frame,
        output_dir=tmp_path,
        config={"dataset_descriptor": {"class_column_name": "Outcome"}},
        raise_on_failure=True,
    )
    assert result == (None, None)
    metadata = json.loads((tmp_path / "TSNE_sampling_missing.json").read_text())
    assert metadata["status"] == "skipped" and "Outcome" in metadata["reason"]


def test_variability_cli_overrides_yaml(tmp_path, monkeypatch):
    monkeypatch.setattr(descriptor, "set_runtime_process_name", lambda *args, **kwargs: None)
    path = tmp_path / "settings.yaml"
    path.write_text("dataset_descriptor:\n  tsne_variability_percent: 91.5\n")
    key = "tsne_variability_percent"
    assert descriptor._tsne_options(descriptor.get_config(str(path)))[key] == 91.5
    cli = descriptor.parse_cli_args(["--tsne-variability-percent", "98.25"])
    assert descriptor._tsne_options(descriptor.get_config(str(path), cli))[key] == 98.25
