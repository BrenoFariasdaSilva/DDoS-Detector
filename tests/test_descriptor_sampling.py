"""Streamed t-SNE sampling against independent full population statistics."""

import hashlib
import json
from typing import Any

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

    record: dict[str, Any] = {}
    sample, groups = sample_stream(scans, 512, 42, record, 4000)
    assert len(calls) == 2
    assert record["population"] == n and record["label_column"] == "Attack"
    assert 512 <= len(sample) <= 4000
    assert groups.value_counts().to_dict() == {"a": len(sample) * 3 // 4, "b": len(sample) // 4}
    positions = frame.x.index if len(sample) == n else pd.Index(frame.x).get_indexer(sample.x)
    assert len(np.unique(positions)) == len(sample) and min(positions) >= 0
    pd.testing.assert_series_equal(labels.iloc[positions].reset_index(drop=True), groups)
    assert hashlib.sha256(np.asarray(positions, dtype="<i8")).hexdigest() == record["positions_sha256"]
    scale = frame.var(ddof=0)
    for row in record["attempts"][-1]["classes"]:
        key = row["label"]
        expected = frame[labels == key].var(ddof=0) / scale
        actual = sample[groups == key].var(ddof=0) / scale
        error = (actual - expected).abs().sum() / expected.sum()
        assert error <= 0.05 and row["relative_error"] == pytest.approx(error)
    replay: dict[str, Any] = {}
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
    for labels in (None, pd.Series(["a"] * 1000)):
        record: dict[str, Any] = {}
        assert sample_stream(_batches(frame, labels), 40, 2, record, 63) == (None, None)
        assert [a["size"] for a in record["attempts"]] == [40, 63, 40, 63]
        assert "95%" in record["reason"]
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
    record: dict[str, Any] = {}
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


def test_independent_probe_finds_rare_flag_between_global_doublings():
    # Exactly one positive per 100 minority rows is feasible. Quotas of 64,
    # 128 and 140 cannot reproduce the minority variance within one percent.
    labels = pd.Series(["common"] * 40000 + ["rare"] * 10000, name="kind")
    frame = pd.DataFrame({"flag": [0.0] * 49900 + [1.0] * 100})
    record: dict[str, Any] = {}
    sample, classes = sample_stream(_batches(frame, labels, 913), 320, 42, record, 700)
    assert len(sample) == 500
    assert classes.value_counts().to_dict() == {"common": 400, "rare": 100}
    assert sample[classes == "rare"].flag.sum() == 1
    assert record["class_search"][1]["first_passing_size"] == 100
    failed = record["attempts"][0]["classes"][1]
    assert failed["limiting_feature"] == "flag"
    assert failed["limiting_error_share"] == 1
    assert not failed["passed"]


def test_identical_positions_and_diagnostics_across_chunk_sizes():
    rng = np.random.default_rng(79)
    labels = pd.Series(["m", "m", "b", "c"] * 11000, name="attack")
    frame = pd.DataFrame(
        {
            "binary": rng.integers(0, 2, len(labels)),
            "skewed": rng.lognormal(size=len(labels)),
            "shifted": rng.normal(size=len(labels)) + 1e8,
        }
    )
    original: dict[str, Any] = {}
    sample, groups = sample_stream(_batches(frame, labels, 177), 1600, 7, original, 11000)
    assert sample is not None
    replay: dict[str, Any] = {}
    other, other_groups = sample_stream(_batches(frame, labels, 25000), 1600, 7, replay, 11000)
    assert replay == original
    pd.testing.assert_frame_equal(sample, other)
    pd.testing.assert_series_equal(groups, other_groups)


def test_implicit_random_seed_is_rejected():
    with pytest.raises(ValueError, match="nonnegative integer seed"):
        sample_stream(lambda: iter(()), 100, None, {}, 100)


def test_nonconstant_rare_class_requires_two_rows_before_second_scan():
    labels = pd.Series(["normal"] * 9998 + ["rare"] * 2)
    frame = pd.DataFrame({"x": [0.0] * 9999 + [1.0]})
    calls = []

    def batches():
        calls.append(1)
        yield frame, labels

    record: dict[str, Any] = {}
    assert sample_stream(batches, 2, 42, {}, 2) == (None, None)
    assert calls == [1]
    sample, groups = sample_stream(batches, 2000, 42, record, 7000)
    assert calls == [1, 1, 1]
    assert len(sample) == 2000 and sum(groups == "rare") == 2
    assert record["allocation"] == "constrained"
    assert all(c["passed"] for c in record["attempts"][-1]["classes"])
    assert record["quota_infeasible"]
    assert record["minimum_sample_bound"] == 7500
    rare = record["quota_bounds"][1]
    assert rare["minimum_rows"] == 2 and rare["maximum_rows"] == 1
    assert record["attempts"][1]["quota_only"]
    assert record["attempts"][1]["classes"][0]["reason"] == "not tested"
    assert record["attempts"][1]["classes"][1]["relative_error"] == 1
    json.dumps(record, allow_nan=False)


def test_quota_bounds_are_necessary_even_for_nonmonotone_allocations():
    from types import SimpleNamespace

    from utils.descriptor_sampling import _quota_bounds, _quotas

    counts = {0: 12, 1: 9, 2: 4}
    stats = {k: SimpleNamespace(var_=np.array([1.0])) for k in counts}
    # Class 2 loses its second seat at 10. Rejecting solely
    # based on the allocation at the ceiling would miss a valid option.
    assert _quotas(counts, 10)[2] == 1 and _quotas(counts, 9)[2] == 2
    record: dict[str, Any] = {}
    assert _quota_bounds(counts, stats, 10, record) <= 9
    assert not record["quota_infeasible"]
    assert record["quota_bounds"][2]["maximum_rows"] >= 2


def test_heavy_tailed_feature_quantiles_and_component_diagnostics():
    rng = np.random.default_rng(9)
    frame = pd.DataFrame(rng.lognormal(sigma=1.5, size=(30000, 5)))
    record: dict[str, Any] = {}
    sample, _ = sample_stream(_batches(frame, None), 2000, 42, record, 2000)
    assert sample is not None and len(sample) == 2000
    check = record["attempts"][-1]["classes"][0]
    independent = (sample.var(ddof=0) / frame.var(ddof=0) - 1).abs().mean()
    assert independent <= 0.05 and check["relative_error"] == pytest.approx(independent)
    errors = check["top_errors"]
    assert errors[0]["feature"] == check["limiting_feature"]
    assert sum(e["error_share"] for e in errors) == pytest.approx(1)
    for entry in errors:
        column = int(entry["feature"])
        assert entry["expected"] == pytest.approx(1)
        assert entry["observed"] == pytest.approx(sample[column].var(ddof=0) / frame[column].var(ddof=0))


def test_boundary_and_nonmonotone_ranking():
    from types import SimpleNamespace

    from utils.descriptor_sampling import _rank, _verify

    # Population variance 20, selected variance 19 exactly from integer rows.
    pool = SimpleNamespace(rows=np.array([[-6.0], [6.0], [-2.0], [2.0], [-6.0], [6.0], [0.0], [0.0]]))
    stats = SimpleNamespace(n_samples_seen_=16, mean_=np.zeros(1), var_=np.array([20.0]))
    result = _verify(pool, np.arange(8), stats, np.ones(1), ["x"])
    assert result["relative_error"] == 0.05 and result["passed"]
    stats.var_[0] += 1e-6
    assert not _verify(pool, np.arange(8), stats, np.ones(1), ["x"])["passed"]

    def score(error, deviation, size):
        return _rank(dict(classes=[dict(relative_error=error)], total_variation=deviation, size=size))

    assert score(0.06, 0.1, 90) < score(0.07, 0, 100)
    assert score(0.06, 0, 100) < score(0.06, 0.1, 90)
    assert score(0.06, 0, 90) < score(0.06, 0, 100)


def test_constrained_coverage_exact_budget_and_replay():
    labels = pd.Series(["bulk"] * 10000 + [f"rare{i}" for i in range(30)])
    frame = pd.DataFrame({"x": np.zeros(len(labels))})
    assert sample_stream(_batches(frame, labels), 30, 42, {}, 30) == (None, None)
    audits: list[dict] = []
    for chunk in (513, 11000):
        audit: dict = {}
        rows, groups = sample_stream(_batches(frame, labels, chunk), 31, 42, audit, 31)
        assert len(rows) == groups.nunique() == 31
        assert audit["quota_infeasible"] and audit["coverage_bound"] == 31
        assert audit["allocation"] == "constrained"
        audits.append(audit)
    assert audits[0] == audits[1]


def test_grow_total_before_displacing_a_passing_class():
    frame = pd.DataFrame({"x": np.r_[np.arange(1000) % 100 == 0, np.zeros(1001)]})
    labels = pd.Series(["a"] * 1000 + ["b"] * 1000 + ["c"])
    audit: dict = {}
    sample, groups = sample_stream(_batches(frame, labels), 100, 42, audit, 320)
    assert len(sample) == 200
    assert groups.value_counts().to_dict() == {"a": 100, "b": 99, "c": 1}
    assert audit["best_candidate"]["total_variation"] < 0.005


def test_variability_changes_sample_acceptance():
    frame = pd.DataFrame({"x": np.random.default_rng(37).normal(size=400)})
    for target in (85, 100):
        record: dict[str, Any] = {"tsne_variability_percent": target}
        sample, _ = sample_stream(_batches(frame, None), 40, 42, record, 40)
        if target == 100:
            assert sample is None and "100%" in record["reason"]
        else:
            assert sample is not None
            assert abs(sample.x.var(ddof=0) / frame.x.var(ddof=0) - 1) <= 0.15
