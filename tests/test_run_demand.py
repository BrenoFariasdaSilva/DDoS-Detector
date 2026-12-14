"""Allocation-model regressions. Large cases describe shapes, never datasets."""

import json
import sys
from unittest.mock import patch

import pytest

from classifiers.catalog import MODULES
from utils.stacking.run_demand import estimate_fit

GIB = 1 << 30
ORIGINAL, LOADED, TRAIN = 48_699_876, 50_063_112, 38_959_900
STAGED_FILES = 55_012_687_934
WIDTHS = {"Full Features": 68, "PCA Components": 48, "GA Features": 20, "RFE Features": 10, "Extra Trees Features": 20}


def fixture(classifier="KNN", feature="RFE Features", ratio=None, **overrides):
    """Assume eligible=loaded, full quotas, float64, CPU, 4 KiB pages,
    72 B per original target, sequence metadata, and disk candidate chunks.
    None of these assumptions represents observed production resource usage.
    """
    task = dict(
        classifier_name=classifier,
        feature_set=feature,
        expected_n_features=WIDTHS[feature],
        augmentation_ratio=ratio,
        expected_parameters={"device": "cpu"},
    )
    options = dict(
        rows=ORIGINAL,
        width=68,
        classes=13,
        dtype="float64",
        synthetic_rows=LOADED,
        synthetic_dtype="float64",
        synthetic_quota=round(TRAIN * (ratio or 0)),
        disk_backed=True,
        config={},
        metadata_bytes=72 * ORIGINAL,
        include_metadata=True,
    )
    with patch("utils.stacking.run_demand.os.sysconf", return_value=4096, create=True):
        return estimate_fit(task, **{**options, **overrides})


@pytest.mark.parametrize(
    ("ratio", "old_private", "old_disk", "new_private", "new_disk"),
    [
        (None, 177657147648, 118438098432, 63602791296, 39664357088),
        (0.25, 199864291104, 133242860736, 63602791296, 74417637008),
        (0.50, 222071434560, 148047623040, 63602791296, 82677135808),
        (0.75, 244278578016, 162852385344, 63602791296, 90936634608),
        (1.0, 266485721472, 177657147648, 63914469984, 99196133408),
    ],
)
def test_production_shapes_only(ratio, old_private, old_disk, new_private, new_disk):
    """Former whole-run reservation at c5a75a41 vs modeled single RFE KNN."""
    # Fixture inputs only. No swap, cgroup clamp or credit for allocated pages.
    total, available, disk, overhead = 125 * GIB, 118 * GIB, 250 * GIB, GIB
    budget = available - total // 10  # 90% configured pressure threshold.
    assert budget == 113279762432
    matrix = ORIGINAL * (8 * 68 + 64)
    augmented = 1 + (ratio or 0)
    assert int(matrix * (3 + 3 * augmented)) == old_private > total
    assert int(matrix * (2 + 2 * augmented)) == old_disk
    if ratio == 1:
        assert 2 * old_private + STAGED_FILES == 587984130878

    demand = fixture(ratio=ratio)
    assert demand.private_bytes == new_private
    assert demand.scratch_bytes == new_disk < disk
    assert demand.resident_bytes == (27366332544 if ratio else 26492732544) < STAGED_FILES
    assert (
        demand.resident_bytes + new_private + overhead < budget < demand.resident_bytes + 2 * (new_private + overhead)
    )
    assert demand.details["test_rows"] == 9_739_976
    assert demand.details["train_rows"] == TRAIN + round(TRAIN * (ratio or 0))
    assert demand.details["selected_matrix_bytes"] == (ORIGINAL + round(TRAIN * (ratio or 0))) * 10 * 8
    # List of copied windows plus contiguous 3D tensors alone rule this out,
    # even without the shared source, runtime, or recurrent model.
    sequence = fixture("LSTM", "Full Features", ratio)
    assert sequence.details["model_workspace_bytes"]["window_tensors"] > budget
    assert sequence.fit_bytes > budget


@pytest.mark.parametrize("feature", WIDTHS)
def test_selected_representations_keep_upstream_width(feature):
    d = fixture(feature=feature, ratio=1.0)
    e = d.details
    assert e["phase_bytes"]["split"] == 63602791296
    assert e["full_matrix_bytes"] == (TRAIN + ORIGINAL) * 68 * 8
    assert e["selected_matrix_bytes"] == (TRAIN + ORIGINAL) * WIDTHS[feature] * 8
    assert e["phase_bytes"][e["preparation_peak_phase"]] == d.preparation_bytes
    assert e["phase_bytes"][e["fit_peak_phase"]] == d.fit_bytes
    assert e["live_fit_bytes"] < d.fit_bytes
    assert e["fit_resident_bytes"] == 0
    assert e["output_bytes"] == 2 * e["persistent_output_bytes"] <= d.fit_scratch_bytes
    if feature == "PCA Components":
        # Original-only PCA fit followed by projection and concatenation.
        assert e["phase_bytes"]["pca"] >= e["full_matrix_bytes"] + 2 * 2 * TRAIN * 48 * 8


def test_observed_shape_dtype_and_candidate_bounds():
    options = dict(ratio=0.5, synthetic_rows=1_000_000, synthetic_quota=None)
    provisional = fixture(**options)
    assert provisional.details["synthetic_quota"] == 1_000_000
    assert provisional.details["quota_source"] == "supply_bound"
    observed = fixture(**options, train_rows=TRAIN + 1_000, test_rows=ORIGINAL - TRAIN, fit_dtype="float32")
    assert observed.details["synthetic_quota"] == 1_000
    assert observed.details["quota_source"] == "observed"
    assert observed.details["selected_matrix_bytes"] == (ORIGINAL + 1_000) * 10 * 4
    assert observed.fit_bytes < provisional.fit_bytes
    with pytest.raises(ValueError, match="quota"):
        fixture(**options, train_rows=TRAIN + 1_000_001)
    assert fixture(dtype="float32").private_bytes < fixture().private_bytes
    assert fixture(dtype="int32").details["fit_dtype"] == "float64"
    assert fixture(metadata_bytes=ORIGINAL * 100).private_bytes > fixture().private_bytes
    assert fixture(ratio=1, disk_backed=False).private_bytes > fixture(ratio=1).private_bytes


def sample(name, params=None, **task):
    return estimate_fit(
        dict(classifier_name=name, expected_parameters={"device": "cpu", **(params or {})}, **task),
        rows=20_000,
        width=32,
        classes=4,
        config={},
    )


@pytest.mark.parametrize("name", MODULES)
def test_every_registered_estimator_has_explicit_costs(name):
    d = sample(name)
    assert 0 < d.private_bytes < sys.maxsize
    assert d.details["confidence"] == "modeled"
    assert d.details["model_workspace_bytes"]
    assert d.details["retained_model_bytes"] > 0
    json.dumps(d.details, allow_nan=False)


def test_tree_ceilings_hpo_members_and_forest_mapping_lifetimes():
    tree = sample("Decision Tree", {"max_depth": 3})
    forest = sample("Random Forest", {"n_estimators": 5, "max_depth": 3})
    assert forest.details["retained_model_bytes"] == tree.details["retained_model_bytes"] * 5
    assert forest.fit_bytes < sample("Random Forest").fit_bytes
    assert fixture("Random Forest").details["forest_cast_disk_bytes"] == 0
    assert fixture("Random Forest", ratio=1).details["forest_cast_disk_bytes"] == (TRAIN + ORIGINAL) * 10 * 4
    assert fixture("Extra Trees", ratio=1).details["forest_cast_disk_bytes"] == 0
    stack = sample("StackingClassifier", ensemble_parameters={"KNN": {}, "SVM": {}, "Decision Tree": {}})
    # SVM excluded by build_evaluation_stacking_model.
    assert stack.details["model_workspace_bytes"]["meta_probabilities"] == 16_000 * 4 * 2 * 8 * 2
    assert stack.fit_bytes > sample("KNN").fit_bytes
    assert sample("KNN", execution_mode="separate_files").details["split_disk_bytes"] == 0


def test_accelerator_controls_preserve_cache_parameter_identity():
    cpu = sample("LSTM", {"sequence_stride": 2})
    gpu = sample("LSTM", resource_parameters={"device": "cuda:1", "sequence_stride": 1})
    assert cpu.accelerator_bytes == 0 < gpu.accelerator_bytes
    assert gpu.details["device"] == "cuda:1"
    assert cpu.fit_bytes < gpu.fit_bytes
    with patch("utils.stacking.run_demand._device", side_effect=AssertionError("diagnostic must not probe")):
        auto = estimate_fit(
            {"classifier_name": "FT-Transformer"}, rows=100, width=8, classes=2, config={}, preliminary=True
        )
    assert auto.details["device"] == "auto"
    assert auto.details["confidence"] == "preliminary"


def test_unverified_or_unsupported_is_not_free():
    options: dict = dict(rows=0, width=0, classes=0, config={})
    with pytest.raises(ValueError, match="requires"):
        estimate_fit({}, **options)
    unresolved = estimate_fit({}, **options, preliminary=True)
    for demand in (unresolved, sample("unregistered")):
        assert demand.fit_bytes >= sys.maxsize
        assert demand.details["confidence"] == "unknown"
