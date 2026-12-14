"""Allocation-model regressions. Large cases describe shapes, never datasets."""

import json
import sys
from unittest.mock import patch

import pytest

from classifiers.catalog import MODULES
from utils.stacking.run_demand import estimate_fit
from utils.stacking.run_budget import RunBudget, RunTask, decide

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
    # Even a single full dense eager partition pair exceeds this budget.
    count = ORIGINAL + round(TRAIN * (ratio or 0))
    assert (count - 14) * 8 * 68 * 8 > budget
    sequence = fixture("LSTM", "Full Features", ratio)
    assert sequence.details["model_workspace_bytes"]["sequence_indices"] == (2 * count - 14) * 4
    assert sequence.fit_bytes < (count - 14) * 8 * 68 * 8


@pytest.mark.parametrize("ratio", [None, 0.25, 0.50, 0.75, 1.0])
@pytest.mark.parametrize("feature", WIDTHS)
def test_indexed_sequence_production_shapes(feature, ratio):
    """Across all ratios only the gathered batch expands the sequence dimension."""
    count = ORIGINAL + round(TRAIN * (ratio or 0))
    demand = fixture("LSTM", feature, ratio)
    work = demand.details["model_workspace_bytes"]
    assert "window_tensors" not in work and "window_list_and_grouping" not in work
    assert work["sequence_indices"] == (count * 2 - 14) * 4
    assert work["window_labels"] == (count - 14) * 8
    assert work["batch_gather_cast"] == 4096 * 8 * WIDTHS[feature] * 12
    assert work["batch_positions"] == 4096 * 8 * 16
    assert work["mixed_label_scan"] == 32 * (1 << 20)
    assert work["previous_sequence_batch"] == 1024 * 8 * WIDTHS[feature] * 4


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


def forest_case(*, threshold=0, ratio=0.25, dataset="fixture", spill=False, params=None, bound=True):
    model = {
        "n_jobs": 1,
        "random_state": 42,
        "n_estimators": 100,
        "warm_start": False,
        "oob_score": False,
        **(params or {}),
    }
    memory = {
        "spill_min_array_nbytes": 0,
        "disk_forest_min_train_nbytes": threshold,
        "spill_full_feature_arrays_after_full_eval": spill,
    }
    task = {
        "classifier_name": "Random Forest",
        "augmentation_ratio": ratio,
        "dataset": dataset,
        "expected_model": "RandomForestClassifier",
        "resource_parameters": model if bound else {},
    }
    return estimate_fit(
        task, rows=10_000, width=8, classes=3, synthetic_rows=5_000, config={"stacking": {"memory_management": memory}}
    )


def test_disk_forest_cast_and_archive_thresholds_are_independent():
    # 8,000 original train rows + 2,000 synthetic. Eligibility uses the
    # post-cast float32 matrix even if spilling the cast is disabled.
    boundary = 10_000 * 8 * 4
    disk = forest_case(threshold=boundary)
    ram = forest_case(threshold=boundary + 1)
    tree = (2 * 10_000 - 1) * (64 + 3 * 8)
    info = disk.details
    assert info["forest_cast_disk_bytes"] == 0
    assert info["forest_storage"] == "disk"
    assert info["model_workspace_bytes"]["single_tree"] == tree
    assert info["retained_model_bytes"] == 0
    assert info["phase_bytes"]["tree_serialization"] >= info["live_fit_bytes"] + tree
    assert info["phase_bytes"]["tree_deserialization"] >= info["live_fit_bytes"] + 3 * tree
    assert info["forest_archive_bytes"] > tree * 100
    assert ram.details["retained_model_bytes"] == tree * 100
    assert ram.details["forest_archive_bytes"] == 0
    assert disk.fit_bytes < ram.fit_bytes
    assert forest_case(threshold=-1, spill=True).details["forest_cast_disk_bytes"] == 12_000 * 8 * 4


@pytest.mark.parametrize(
    "options",
    [
        {"dataset": None},
        {"ratio": None},
        {"threshold": -1},
        {"params": {"n_jobs": 2}},
        {"params": {"n_jobs": -1}},
        {"params": {"n_jobs": None}},
        {"params": {"random_state": None}},
        {"params": {"warm_start": True}},
        {"params": {"oob_score": True}},
    ],
)
def test_disk_forest_does_not_credit_incompatible_paths(options):
    info = forest_case(**options).details
    assert info["forest_storage"] == "ram"
    assert info["forest_archive_bytes"] == 0 < info["retained_model_bytes"]


def test_unknown_forest_settings_and_ensemble_never_assume_streaming():
    info = forest_case(bound=False).details
    assert info["forest_storage"] == "uncertain"
    assert info["forest_archive_bytes"] > info["retained_model_bytes"] > 0
    stack = sample(
        "StackingClassifier",
        augmentation_ratio=0.25,
        ensemble_parameters={"Random Forest": {"n_jobs": 1, "random_state": 42, "n_estimators": 100}},
    )
    assert stack.details["forest_archive_bytes"] == 0
    assert stack.details["retained_model_bytes"] > 0


def test_disk_forest_separate_devices_and_post_preparation_handoff():
    demand = forest_case(spill=True)
    info = demand.details
    scratch = info["forest_archive_bytes"] + info["forest_cast_disk_bytes"]
    output = info["output_bytes"]
    assert output == info["persistent_output_bytes"] > info["forest_archive_bytes"]
    assert info["future_fit_disk_bytes"] == scratch + output < demand.fit_scratch_bytes
    fit = RunTask(2, None, demand.fit_bytes, info["future_fit_disk_bytes"], details=info)
    limits = RunBudget(demand.fit_bytes, scratch, 1, output_bytes=output)
    assert decide(fit, budget=limits)["allowed"]
    assert decide(fit, budget=RunBudget(GIB, scratch - 1, 1, output_bytes=output))["reason"] == "scratch capacity"
    assert decide(fit, budget=RunBudget(GIB, scratch, 1, output_bytes=output - 1))["reason"] == "output capacity"
    assert decide(fit, budget=RunBudget(GIB, scratch + output, 1))["allowed"]


@pytest.mark.parametrize("normalization", ["layer_norm", "none"])
@pytest.mark.parametrize("hidden,head", [(128, (64,)), (4, (256,)), (16, (24, 12))])
def test_lstm_estimated_parameters_match_actual_network(normalization, hidden, head):
    """Count recurrent, normalization and classifier parameters in the retained model."""
    import torch
    from lstm import LSTMClassifier
    from utils.stacking.run_demand import _neural

    params = dict(hidden_size=hidden, classifier_hidden_dims=head, normalization=normalization, device="cpu")
    with torch.random.fork_rng(devices=[]):
        net = LSTMClassifier(**params).build_network(20, 13)
    model = _neural("LSTM", params, 1024, 256, 20, 13, 8, False)
    assert model.retained == sum(t.numel() * t.element_size() for t in net.state_dict().values())
    assert model.work["training_tensors"] >= 1024 * 4 * 4 * sum(head)
