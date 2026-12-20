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
        from utils.stacking.pca_replay import RECORD_BYTES

        assert e["pca_replay_bytes"] == RECORD_BYTES
        assert e["phase_bytes"]["pca_replay"] >= e["full_matrix_bytes"] + e["selected_matrix_bytes"] + 2**20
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


def test_initial_production_grants_and_column_gather_transition():
    """Reconstruct the logged pair. Depth seven reproduces the observed GB ceiling, as a fixture assumption."""
    from utils.stacking.run_budget import Reservation
    from utils.stacking.run_resources import Reservations

    startup = 491_470_848
    limits = RunBudget(116_417_038_336, 900_608_440_320, 8)

    def prep(run, demand):
        return RunTask(
            run,
            None,
            demand.preparation_bytes,
            demand.preparation_scratch_bytes,
            resident_bytes=demand.resident_bytes,
            details={**demand.details, "phase": "prepare", "output_bytes": 0},
        )

    for gather, needed in [(False, 174_122_298_576), (True, 164_148_562_992)]:
        parameters = dict(metadata_bytes=8_084_179_416, column_gather=gather)
        gb = fixture(
            "Gradient Boosting",
            "Full Features",
            0.25,
            config={"models": {"gradient_boosting": {"max_depth": 7}}},
            **parameters,
        )
        second = fixture("XGBoost", "GA Features", **parameters)
        one, two = prep(1, gb), prep(2, second)
        assert gb.details["metadata_bytes"] == 16_394_656_008
        result = decide(
            two, budget=limits, active=[Reservation(one, startup)], overhead=startup, shared_bytes=STAGED_FILES
        )
        assert result["required_memory_bytes"] == needed
        assert result["required_scratch_bytes"] == 95_065_303_568
        assert result["resident_bytes"] == 27_366_332_544
        assert result["reason"] == "memory capacity"
        assert decide(one, budget=limits)["required_memory_bytes"] == (95_265_976_920 if gather else 100_252_844_712)
        fit = Reservations.phase(gb)
        assert fit.private_bytes == 100_571_908_848
        # Replay the reported historic credit separately. An inline grant today earns zero startup credit.
        inline = RunTask(1, None, fit.private_bytes, fit.scratch_bytes, details=fit.details)
        assert decide(inline, budget=limits, observed=385_982_464)["required_memory_bytes"] == 100_185_926_384
        assert decide(inline, budget=limits)["allowed"]
        assert not decide(two, budget=limits, active=[Reservation(inline, startup)], overhead=startup)["allowed"]
        same = prep(2, gb)
        assert decide(same, budget=limits, active=[Reservation(one)])["resident_bytes"] == 28_239_932_544


def test_historical_estimator_threads_bound_before_peer_admission():
    """Use the effective historical CPU parameters even if YAML requests a single thread."""
    from utils.stacking.run_budget import Reservation, cpu_claim

    task = {
        "classifier_name": "LSTM",
        "expected_n_features": 20,
        "feature_set": "GA Features",
        "resource_parameters": {"torch_threads": 6, "data_loader_workers": 2, "device": "cpu"},
    }
    cfg = {"models": {"lstm": {"torch_threads": 1}}}
    demand = estimate_fit(task, rows=10000, width=68, classes=13, dtype="float64", config=cfg)
    first = RunTask(2, None, 1, details={**demand.details, "phase": "fit", "output_bytes": 0})
    second = RunTask(6, None, 1, details={"phase": "prepare"})
    result = decide(
        second, budget=RunBudget(10, 10, 8), active=[Reservation(first, cpus=cpu_claim(first, cfg, 8, spawned=True))]
    )
    assert result["reason"] == "CPU capacity" and result["required_cpus"] == 9


def test_stacking_nested_cv_includes_concurrent_member_and_fold_copies():
    """The 10-fold call receives the same job count as the outer member pool."""

    def workspace(jobs):
        demand = estimate_fit(
            {"classifier_name": "StackingClassifier", "ensemble_parameters": {"KNN": {}, "Decision Tree": {}}},
            rows=20_000,
            width=10,
            classes=4,
            config={"evaluation": {"n_jobs": jobs}},
        )
        return demand.details["model_workspace_bytes"]

    serial, pair, many = map(workspace, (1, 2, 12))
    assert pair["fold_copies"] == 4 * serial["fold_copies"]
    assert many["fold_copies"] == 20 * serial["fold_copies"]
    assert pair["base_fits"] > 2 * serial["base_fits"]


def test_prediction_admission_with_bounded_mapped_scaling():
    """Replay refusals without applying the verified retained-input credit twice."""
    from utils.stacking.run_budget import Reservation

    options = dict(metadata_bytes=8_084_179_416, column_gather=True)
    original = fixture("XGBoost", "GA Features", **options)
    current = fixture("XGBoost", "GA Features", **options, mapped_splits=True)
    assert original.preparation_bytes == 67_899_644_376
    assert current.details["phase_bytes"]["scale"] == 49_666_411_176
    assert current.details["preparation_peak_phase"] == "subset"
    assert current.preparation_bytes == 51_848_165_736
    assert current.resident_bytes == original.resident_bytes == 26_492_732_544
    assert current.scratch_bytes == original.scratch_bytes
    overhead = 655_634_432
    active = fixture(
        "KNN",
        "Full Features",
        0.5,
        **options,
        config={"models": {"knn": {"n_neighbors": 11, "weights": "distance", "n_jobs": 1}}},
        mapped_splits=True,
    )
    assert active.preparation_bytes == 55_595_676_376
    assert active.fit_bytes == 91_959_727_464
    prediction = active.fit_bytes - active.details["retained_input_bytes"]
    assert prediction + overhead == 60_824_083_496
    for available, required, initial, credit in (
        (116_417_513_472, 164_476_890_160, 67_899_644_376, 0),
        (115_943_802_880, 164_408_073_264, 67_899_644_376, 68_816_896),
        (116_011_665_408, 187_663_373_248, active.fit_bytes, 0),
        (115_897_382_912, 155_872_094_848, prediction, 0),
    ):
        preparing = initial == original.preparation_bytes
        for peer in (original, current):
            first = RunTask(
                1,
                None,
                active.preparation_bytes if preparing and peer is current else initial,
                resident_bytes=active.resident_bytes if preparing else 0,
                details={"original_resident_bytes": original.resident_bytes},
            )
            second = RunTask(2, None, peer.preparation_bytes, resident_bytes=peer.resident_bytes)
            result = decide(
                second,
                budget=RunBudget(available, 250 * GIB, 64),
                overhead=overhead,
                active=[Reservation(first, overhead, credit)],
            )
            assert result["reason"] == "memory capacity"
            reduction = initial - first.private_bytes + original.preparation_bytes - peer.preparation_bytes
            assert result["required_memory_bytes"] == required - reduction
    assert result["required_memory_bytes"] - available == 23_923_233_296


def test_wait_names_first_pending_classifier_in_group():
    """Keep the planned first fit visible when siblings share preparation."""
    from types import SimpleNamespace
    from utils.stacking.run_resources import Dimensions, Reservations

    keys = [("GA Features", True, None, name) for name in ("XGBoost", "KNN")]
    tasks = [
        dict(classifier_name=key[3], feature_set=key[0], hyperparameters_enabled=True, expected_n_features=20)
        for key in keys
    ]
    grid = SimpleNamespace(selection=SimpleNamespace(plan=keys), tasks=tasks, features=range(68), config={})
    planner = Reservations(grid, Dimensions(100, "float64", 2, 0), False)
    work = planner.build(2, SimpleNamespace(pending=keys))
    assert work.details["classifier"] == "XGBoost"
    assert work.details["hyperparameters_enabled"]
    assert work.phases[keys[1]].details["classifier"] == "KNN"


def test_mapped_pair_with_shared_original_labels():
    """Sweep rounded incident headroom with illustrative overhead and staged dictionary sizes."""
    from utils.stacking.run_budget import Reservation

    overhead = round(0.1496 * GIB)
    for shared in (False, True):
        options = dict(
            metadata_bytes=ORIGINAL * (48 if shared else 166) + (4096 if shared else 0),
            column_gather=True,
            mapped_splits=True,
            candidate_metadata_bytes=LOADED * 14 + 2048,
            config={"models": {"knn": {"n_neighbors": 11, "weights": "distance", "n_jobs": 1}}},
        )
        active = fixture("KNN", "Full Features", 0.5, **options)
        peer = fixture("XGBoost", "GA Features", **options)
        assert active.details["train_rows"] == 58_439_850
        assert active.details["retained_input_bytes"] == 58_439_850 * 68 * 8
        first = RunTask(
            1,
            None,
            active.preparation_bytes,
            resident_bytes=active.resident_bytes,
            details={"original_resident_bytes": active.details["original_resident_bytes"]},
        )
        prediction = RunTask(1, None, active.fit_bytes - active.details["retained_input_bytes"])
        second = RunTask(2, None, peer.preparation_bytes, resident_bytes=peer.resident_bytes)
        for lane, expected, available in (
            (first, 111.677, [108.790]),
            (prediction, 115.122, [i / 1000 for i in range(105742, 105826)]),
        ):

            def check(limit):
                return decide(
                    second,
                    budget=RunBudget(limit, 250 * GIB, 64),
                    overhead=overhead,
                    active=[Reservation(lane, overhead)],
                )

            required = check(0)["required_memory_bytes"]
            if not shared:
                assert round(required / GIB, 3) == expected
            assert all(check(round(value * GIB))["allowed"] == shared for value in available)
            assert [check(required + delta)["allowed"] for delta in (-1, 0, 1)] == [False, True, True]
        assert peer.fit_bytes < peer.preparation_bytes + peer.resident_bytes


@pytest.mark.parametrize("widths", [(68, 1), (1, 68)])
def test_group_reports_largest_preparation_not_last_sibling(widths):
    """Keep the head identity but report the limiting subset allocation."""
    from types import SimpleNamespace
    from utils.stacking.run_resources import Dimensions, Reservations

    keys = [("GA Features", False, None, name) for name in ("XGBoost", "KNN")]
    tasks = [
        dict(classifier_name=key[3], feature_set=key[0], expected_n_features=width)
        for key, width in zip(keys, widths, strict=True)
    ]
    grid = SimpleNamespace(selection=SimpleNamespace(plan=keys), tasks=tasks, features=range(68), config={})
    planner = Reservations(grid, Dimensions(ORIGINAL, "float64", 13, 0, column_gather=True, mapped_splits=True), False)
    work = planner.build(2, SimpleNamespace(pending=keys))
    assert work.details["classifier"] == "XGBoost"
    assert work.details["peak_phase"] == "subset"
    assert work.details["phase_bytes"]["subset"] == work.private_bytes
    assert work.details["selected_width"] == 68
    assert work.details["selected_matrix_bytes"] == ORIGINAL * 68 * 8


def test_sequence_group_charges_synthetic_source_strings_through_fit():
    """A sibling shares the augmented sidecar even if it is not itself an LSTM."""
    from types import SimpleNamespace
    from utils.stacking.run_resources import Dimensions, Reservations

    keys = [("GA Features", False, 0.5, name) for name in ("KNN", "LSTM")]
    tasks = [
        dict(classifier_name=key[3], feature_set=key[0], augmentation_ratio=0.5, expected_n_features=20) for key in keys
    ]
    grid = SimpleNamespace(selection=SimpleNamespace(plan=keys), tasks=tasks, features=range(68), config={})
    dims = Dimensions(ORIGINAL, "float64", 13, 8_084_179_416, LOADED, disk_backed=True)
    from utils.stacking.run_resources import sequence_groups

    grouped = Reservations(grid, dims, True).estimate(keys[0])
    pending = [keys[0], ("RFE Features", False, 0.5, "LSTM")]
    narrowed = Reservations(grid, dims, True, groups=sequence_groups(pending)).estimate(keys[0])
    assert narrowed.details["synthetic_source_bytes"] == 0
    grid.selection.plan = keys[:1]
    grid.tasks = tasks[:1]
    alone = Reservations(grid, dims, True).estimate(keys[0])
    assert narrowed == alone
    extra = grouped.fit_bytes - alone.fit_bytes
    assert extra >= (TRAIN // 2) * sys.getsizeof("synthetic:10")
    assert grouped.details["synthetic_source_bytes"] == extra
    assert grouped.details["phase_bytes"]["chunked_merge"] >= alone.details["phase_bytes"]["chunked_merge"] + extra
