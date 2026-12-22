"""Streamed t-SNE sampling against independent full population statistics."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from utils.descriptor_sampling import sample_stream


def _batches(frame, labels, chunk=283):
    def batches():
        for i in range(0, len(frame), chunk):
            yield frame.iloc[i : i + chunk], None if labels is None else labels.iloc[i : i + chunk]

    return batches


def test_two_scans_proportional_moments_and_replay():
    rng = np.random.default_rng(57)
    n = 32000
    labels = pd.Series(np.tile(["a", "b", "a", "a"], n // 4), name="Attack")
    frame = pd.DataFrame({"x": rng.normal(size=n), "y": rng.exponential(size=n) * 1e8})
    calls = []

    def scans():
        calls.append(1)
        return _batches(frame, labels)()

    record = {}
    sample, groups = sample_stream(scans, 512, 42, record, 4000)
    assert len(calls) == 2
    assert record["population"] == n and record["label_column"] == "Attack"
    assert 512 <= len(sample) <= 4000
    assert groups.value_counts().to_dict() == {"a": len(sample) * 3 // 4, "b": len(sample) // 4}
    positions = frame.x.index if len(sample) == n else pd.Index(frame.x).get_indexer(sample.x)
    assert len(np.unique(positions)) == len(sample) and min(positions) >= 0
    pd.testing.assert_series_equal(labels.iloc[positions].reset_index(drop=True), groups)
    assert hashlib.sha256(positions.astype("<i8")).hexdigest() == record["positions_sha256"]
    scale = frame.var(ddof=0)
    for row in record["attempts"][-1]["classes"]:
        key = row["label"]
        expected = frame[labels == key].var(ddof=0) / scale
        actual = sample[groups == key].var(ddof=0) / scale
        error = (actual - expected).abs().sum() / expected.sum()
        assert error <= 0.01 and row["relative_error"] == pytest.approx(error)
    replay = {}
    sample_stream(scans, 512, 42, replay, 4000)
    assert json.dumps(record, allow_nan=False) == json.dumps(replay, allow_nan=False)


def test_extreme_outside_random_pool_is_available():
    # An ordinary draw misses the last 1%, but a 100-row sample needs one of them.
    import random

    n = 10000
    frame = pd.DataFrame({"x": [0.0] * 9900 + [100.0] * 100})
    seed = next(i for i in range(1000) if max(random.Random(i).sample(range(n), 300)) < 9900)
    sample, labels = sample_stream(_batches(frame, None), 100, seed, {}, 100)
    assert labels is None and sample.x.sum() == 100
    assert sample.x.var(ddof=0) == pytest.approx(frame.x.var(ddof=0))


def test_rejects_dropped_class_and_unrepresentable_extreme():
    frame = pd.DataFrame({"x": [0.0] * 999 + [1.0]})
    for labels in (None, pd.Series(["a"] * 999 + ["b"])):
        record = {}
        assert sample_stream(_batches(frame, labels), 40, 2, record, 63) == (None, None)
        assert [a["size"] for a in record["attempts"]] == [40, 63]
        assert "99%" in record["reason"]
        assert record["selected"] == 0
        assert not record["attempts"][-1]["classes"][-1]["passed"]


def test_constant_and_largest_remainder():
    frame = pd.DataFrame({"x": [1.0] * 60 + [0.0] * 40})
    labels = pd.Series([1] * 60 + [0] * 40)
    rows, classes = sample_stream(_batches(frame, labels, 9), 32, 3, {}, 32)
    assert classes.value_counts().to_dict() == {1: 19, 0: 13}
    assert np.array_equal(rows.x, classes)


def test_census_and_changed_inputs():
    frame = pd.DataFrame({"x": [0.0] * 99 + [1.0]})
    record = {}
    sample, _ = sample_stream(_batches(frame, None), 20, 1, record, 100)
    pd.testing.assert_frame_equal(sample, frame)
    scans = iter([[(frame, None)], [(frame.iloc[:-1], None)]])
    with pytest.raises(ValueError, match="changed"):
        sample_stream(lambda: next(scans), 50, 1, {}, 100)


@pytest.mark.parametrize("change", ["values", "labels", "nonfinite"])
def test_changed_census_is_never_accepted(change):
    frame = pd.DataFrame({"x": np.arange(50, dtype=float)})
    labels = pd.Series(["a", "b"] * 25)
    other = frame.copy()
    classes = labels.copy()
    if change == "labels":
        classes = classes.iloc[::-1]
    else:
        other.iloc[3, 0] = 20 if change == "values" else np.inf
    scans = iter([[(frame, labels)], [(other, classes)]])
    with pytest.raises(ValueError, match="changed|Non-finite"):
        sample_stream(lambda: next(scans), 50, 42, {}, 50)


def test_finite_values_with_overflowing_variance_fail_closed():
    frame = pd.DataFrame({"x": [1e300, -1e300]})
    with pytest.raises(ValueError, match="Non-finite"):
        sample_stream(_batches(frame, None), 2, 42, {}, 2)
