"""Verify adaptive sampling against independent population statistics."""

import numpy as np
import pandas as pd
import pytest

import dataset_descriptor as descriptor


def test_proportional_growth_and_variance():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(200000, 2)), columns=["x", "y"])
    frame["y"] *= 1e6
    labels = pd.Series(np.repeat(["a", "b"], [150000, 50000]))
    sample, classes = descriptor.downsample_with_class_awareness(frame, labels, 128, 42)
    assert 128 < len(sample) < len(frame)
    assert classes.value_counts().to_dict() == {"a": 3 * len(sample) // 4, "b": len(sample) // 4}
    scale = frame.var(ddof=0)
    for key in labels.unique():
        expected = frame[labels == key].var(ddof=0) / scale
        actual = sample[classes == key].var(ddof=0) / scale
        assert (actual - expected).abs().sum() <= 0.01 * expected.sum()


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


def test_small_target_and_constant_features_produce_both_plots(tmp_path):
    frame = pd.DataFrame(np.ones((64, 3)), columns=list("abc"))
    frame["label"] = np.repeat(["a", "b"], 32)
    names = descriptor.generate_tsne_plot(
        "constant.csv", df=frame, sample_size=4, n_iter=300, output_dir=str(tmp_path), raise_on_failure=True
    )
    assert names == ("TSNE_2D_constant.png", "TSNE_3D_constant.png")
    for name in names:
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")
