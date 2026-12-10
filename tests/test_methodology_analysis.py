"""Exact, hand-checkable methodology contrasts."""

import json

import pytest

from Dashboards.research import methodology_analysis as analysis
from utils.stacking import statistics_analysis as producer


def row(
    run=1, *, ratio=0, hp="default", feature="Full Features", model="LSTM", f1=0.890487, accuracy=0.899561, **extra
):
    mode = producer.ORIGINAL if ratio == 0 else producer.AUGMENTED
    source = "Original" if ratio == 0 else f"TrainingAugmented@{int(ratio * 100)}%"
    identity = ("separate_files", source, mode, str(ratio), '["DDoS"]', hp, feature, model)
    return {
        "cache_family": "CACHE-A.csv",
        "experiment_run": run,
        "cache_identity": json.dumps(identity),
        "dataset": "A",
        "execution_mode": "separate_files",
        "cv_method": "split",
        "n_samples_test": 100,
        "model_name": model,
        "model": model,
        "classifier_type": "Individual",
        "feature_set": feature,
        "hyperparameter_mode": hp,
        "experiment_mode": mode,
        "augmentation_ratio": ratio,
        "weighted_f1_score": f1,
        "accuracy": accuracy,
        **extra,
    }


def test_four_tables_and_historical_pair():
    base = row()
    augmented = row(ratio=0.25, f1=0.896412, accuracy=0.907722)
    pair = analysis.analyze_pairs([base, augmented], "Augmentation", "Original", "Augmented 0.25")["pairs"][0]
    assert pair["quality"] == "historical"
    assert pair["delta_weighted_f1_score_pp"] == pytest.approx(0.5925)
    assert pair["delta_accuracy_pp"] == pytest.approx(0.8161)
    assert pair["delta_combined_pp"] == pytest.approx(0.7043)
    tables = analysis.rankings([base, augmented])
    assert all(len(table) == 2 for table in tables.values())
    assert all(table[0]["augmentation_ratio"] == 0.25 for table in tables.values())


def test_missing_metric_rankings_and_ties():
    rows = [
        row(model="A", f1=0.8, accuracy=None),
        row(model="B", f1=None, accuracy=0.9),
        row(model="C", f1=0.8, accuracy=0.8),
        row(model="D", f1=0, accuracy=0),
    ]
    tables = analysis.rankings(rows)
    assert [r["model_name"] for r in tables["f1"]] == ["C", "A", "D"]
    assert [r["model_name"] for r in tables["accuracy"]] == ["B", "C", "D"]
    assert [r["model_name"] for r in tables["combined"]] == ["C", "D"]
    assert tables["combined"][-1]["combined_score"] == 0


def test_no_cross_run_pair_or_duplicate_ambiguity():
    baseline = row()
    candidate = row(2, ratio=0.25)
    result = analysis.analyze_pairs([baseline, candidate], "Augmentation", "Original", "Augmented 0.25")
    assert result["pairs"] == []
    assert all(item["reason"] == "missing counterpart" for item in result["audit"])
    result = analysis.analyze_pairs([baseline, baseline, row(ratio=0.25)], "Augmentation", "Original", "Augmented 0.25")
    assert result["pairs"] == []
    assert result["audit"][0]["reason"] == "ambiguous duplicate"


def test_strict_confounded_and_three_ratio_block():
    evidence = {
        "split_identity": "s1",
        "test_identity": "t1",
        "software_revision": "r1",
        "Hardware": "CPU",
        "device": "cpu",
        "features_list": '["a"]',
        "hyperparameters": '{"C": 1}',
    }
    rows = [row(**evidence), row(ratio=0.25, f1=0.9, **evidence), row(ratio=0.5, f1=0.92, **evidence)]
    pairs = analysis.analyze_pairs(rows, "Augmentation", "Original", "Augmented 0.25")["pairs"]
    assert pairs[0]["quality"] == "strict"
    triples = analysis.ratio_triples(rows, ("Original", "Augmented 0.25", "Augmented 0.5"))
    assert triples[0]["deltas_weighted_f1_score"] == pytest.approx([0.009513, 0.029513, 0.02])
    assert triples[0]["deltas_combined_score"][0] == pytest.approx((0.9 + 0.899561) / 2 - (0.890487 + 0.899561) / 2)
    assert (
        analysis.ratio_triple_audit(rows[:2], ("Original", "Augmented 0.25", "Augmented 0.5"))[0]["reason"]
        == "missing ratio"
    )
    assert analysis.ratio_triples(rows[:2], ("Original", "Augmented 0.25", "Augmented 0.5")) == []
    rows[1]["Hardware"] = "CUDA"
    rows[0]["Hardware"] = "CPU"
    assert (
        analysis.analyze_pairs(rows, "Augmentation", "Original", "Augmented 0.25")["pairs"][0]["quality"]
        == "confounded"
    )


def test_paired_summary_and_interaction():
    rows = [
        row(ratio=ratio, hp=hp, f1=value, accuracy=value)
        for (ratio, hp, value) in (
            (0, "default", 0.6),
            (0, "optimized", 0.7),
            (0.25, "default", 0.65),
            (0.25, "optimized", 0.9),
        )
    ]
    blocks = analysis.interactions(
        rows, ("Augmentation", "Hyperparameters"), (("Original", "Augmented 0.25"), ("default", "optimized"))
    )
    assert len(blocks) == 1
    assert blocks[0]["interaction"] == pytest.approx(0.15)
    assert (
        analysis.interactions(
            rows[:3], ("Augmentation", "Hyperparameters"), (("Original", "Augmented 0.25"), ("default", "optimized"))
        )
        == []
    )
    pairs = analysis.analyze_pairs(
        [row(), row(ratio=0.25, f1=0.9), row(2), row(2, ratio=0.25, f1=0.8)],
        "Augmentation",
        "Original",
        "Augmented 0.25",
    )["pairs"]
    summary = analysis.paired_summary(pairs)
    assert summary["n"] == 2
    assert summary["mean"] == pytest.approx((0.009513 - 0.090487) / 2)
    assert summary["sample_sd"] is not None


def test_interaction_allows_factor_dependent_metadata_on_four_edges():
    rows = [
        row(
            ratio=ratio,
            hp=hp,
            f1=value,
            hyperparameters='{"C": 1}' if hp == "default" else '{"C": 2}',
            n_samples_train=100 if ratio == 0 else 125,
            split_identity="s1",
            test_identity="t1",
            software_revision="r1",
        )
        for ratio, hp, value in (
            (0, "default", 0.6),
            (0, "optimized", 0.7),
            (0.25, "default", 0.65),
            (0.25, "optimized", 0.9),
        )
    ]
    blocks = analysis.interactions(
        rows,
        ("Augmentation", "Hyperparameters"),
        (("Original", "Augmented 0.25"), ("default", "optimized")),
    )
    assert len(blocks) == 1
    assert blocks[0]["quality"] == "historical"


def test_joint_synthetic_test_mode_is_confounded():
    base = row()
    synthetic = row(ratio=0.25)
    identity = json.loads(synthetic["cache_identity"])
    identity[2] = "augmented_testing"
    synthetic["cache_identity"] = json.dumps(identity)
    result = analysis.joint_configuration_pairs([base, synthetic], base["cache_identity"], synthetic["cache_identity"])
    assert len(result["pairs"]) == 1
    assert result["pairs"][0]["quality"] == "confounded"
    assert "synthetic_test_mode" in result["pairs"][0]["evidence_fields"]


def test_joint_ablation_and_common_run_ranking():
    base = row(run=1)
    candidate = row(run=1, ratio=0.25, hp="optimized", feature="RFE", f1=0.95)
    joint = analysis.joint_configuration_pairs([base, candidate], base["cache_identity"], candidate["cache_identity"])
    assert len(joint["pairs"]) == 1
    assert joint["pairs"][0]["changed_factors"] == ["augmentation", "hp", "feature"]
    assert joint["pairs"][0]["delta_weighted_f1_score"] == pytest.approx(0.059513)
    assert not analysis.joint_configuration_pairs(
        [base, {**candidate, "experiment_run": 2}], base["cache_identity"], candidate["cache_identity"]
    )["pairs"]

    alternatives = [
        candidate,
        row(ratio=0.25, hp="optimized", f1=0.94),
        row(ratio=0.25, feature="RFE", f1=0.93),
        row(hp="optimized", feature="RFE", f1=0.92),
    ]
    ablation = analysis.one_factor_removals(alternatives, candidate["cache_identity"])
    assert len(ablation["pairs"]) == 3
    assert all(len(item["changed_factors"]) == 1 for item in ablation["pairs"])

    observations = [
        row(1, model="A", f1=0.8),
        row(2, model="A", f1=0.9),
        row(1, model="B", f1=0.85),
        row(2, model="B", f1=0.95),
        row(3, model="B", f1=1),
    ]
    common = analysis.aggregate_rankings(observations)
    assert common["f1"][0]["representative"]["model_name"] == "B"
    assert common["f1"][0]["observed_runs"] == [1, 2]
    assert common["f1"][0]["mean_score"] == pytest.approx(0.9)
    available = analysis.aggregate_rankings(observations, common_runs=False)
    assert available["f1"][0]["observed_runs"] == [1, 2, 3]


def test_lower_is_better_summary_direction_and_environment_cohorts():
    pair = {"experiment_run": 1, "delta_elapsed_time_s": -2}
    summary = analysis.paired_summary([pair], "elapsed_time_s")
    assert summary["improved"] == 1 and summary["worsened"] == 0
    assert summary["sample_sd"] is None
    rows = [row(model="A", Hardware="CPU"), row(model="B", Hardware="CUDA")]
    ranked = analysis.aggregate_rankings(rows)
    assert len(ranked["f1"]) == 2
    assert {item["environment"][0] for item in ranked["f1"]} == {"CPU", "CUDA"}


def test_observation_rankings_are_context_local():
    rows = [
        row(model="A", f1=0.8, Hardware="CPU"),
        row(model="B", f1=0.9, Hardware="CPU"),
        row(model="C", f1=0.99, Hardware="CUDA"),
        row(2, model="D", f1=1, Hardware="CPU"),
    ]
    ranked = analysis.rankings(rows)["f1"]
    assert [item["rank"] for item in ranked] == [1, 2, 1, 1]
    assert len({str(item["rank_scope"]) for item in ranked}) == 3


def test_triple_rejects_conflict_between_positive_ratios():
    rows = [row(), row(ratio=0.25, Hardware="CPU"), row(ratio=0.5, Hardware="CUDA")]
    levels = ("Original", "Augmented 0.25", "Augmented 0.5")
    assert analysis.ratio_triples(rows, levels) == []
    assert analysis.ratio_triple_audit(rows, levels)[0]["reason"] == "confounded"


def test_ratio_levels_preserve_persisted_decimal_identity():
    baseline = row()
    candidate = row(ratio=0.25)
    distinct = row(ratio=0.25)
    identity = json.loads(distinct["cache_identity"])
    identity[3] = "0.25000000000000001"
    distinct["cache_identity"] = json.dumps(identity)
    assert analysis.level(candidate, "Augmentation") == "Augmented 0.25"
    assert analysis.level(distinct, "Augmentation") == "Augmented 0.25000000000000001"
    pairs = analysis.analyze_pairs([baseline, candidate, distinct], "Augmentation", "Original", "Augmented 0.25")
    assert len(pairs["pairs"]) == 1


def test_configuration_paired_runs_are_metric_specific():
    observations = [
        row(1),
        row(1, ratio=0.25, f1=0.9),
        row(2),
        row(2, ratio=0.25, f1=0.8),
        row(3),
        row(3, ratio=0.25, f1=None),
    ]
    pairs = analysis.analyze_pairs(observations, "Augmentation", "Original", "Augmented 0.25")["pairs"]
    summaries = analysis.paired_configuration_summaries(pairs, selected_runs=(1, 2, 3))
    assert len(summaries) == 1
    result = summaries[0]
    assert result["n"] == 2 and result["run_ids"] == [1, 2] and result["missing_runs"] == [3]
    assert result["mean_delta"] == pytest.approx((0.009513 - 0.090487) / 2)
    assert result["sample_sd"] == pytest.approx(0.1 / 2**0.5)
    assert result["ci_lower"] is None
    single = analysis.paired_configuration_summaries(pairs[:1])[0]
    assert single["n"] == 1 and single["sample_sd"] is None and single["ci_upper"] is None


def test_repeated_runs_keep_distinct_persisted_splits_together():
    evidence = {
        "Hardware": "CPU",
        "device": "cpu",
        "software_revision": "rev1",
        "features_list": '["a"]',
        "hyperparameters": '{"C": 1}',
    }
    observations = [
        row(1, split_identity="split-1", test_identity="test-1", **evidence),
        row(1, ratio=0.25, f1=0.9, split_identity="split-1", test_identity="test-1", **evidence),
        row(2, split_identity="split-2", test_identity="test-2", **evidence),
        row(2, ratio=0.25, f1=0.8, split_identity="split-2", test_identity="test-2", **evidence),
    ]
    pairs = analysis.analyze_pairs(observations, "Augmentation", "Original", "Augmented 0.25")["pairs"]
    result = analysis.paired_configuration_summaries(pairs)[0]
    assert result["n"] == 2 and result["run_ids"] == [1, 2]
    assert result["environment_by_run"][1]["split_identity"] == "split-1"
    assert result["environment_by_run"][2]["test_identity"] == "test-2"
    assert result["environment_variation"] == []
    observations[3]["Hardware"] = "CUDA"
    changed = analysis.analyze_pairs(observations, "Augmentation", "Original", "Augmented 0.25")["pairs"]
    assert changed[1]["quality"] == "confounded"


def test_pareto_ties_missing_cost_and_feature_count():
    rows = [
        row(model="A", f1=0.9, elapsed_time_s=10, n_features=12),
        row(model="B", f1=0.9, elapsed_time_s=10, n_features=7),
        row(model="C", f1=0.8, elapsed_time_s=12, n_features=3),
        row(model="D", f1=0.95, elapsed_time_s=20, n_features=None),
        row(model="E", f1=0.99, elapsed_time_s=None, n_features=5),
        row(2, model="F", f1=0.7, elapsed_time_s=1, n_features=2),
    ]
    points = analysis.pareto_tradeoff(rows)
    assert len(points) == 5
    assert [point["pareto_optimal"] for point in points[:4]] == [True, True, False, True]
    assert points[-1]["pareto_optimal"] is True  # Separate run cohort.
    features = analysis.feature_count_tradeoff(rows)
    assert len(features) == 5
    assert {item["feature_count"] for item in features} == {12, 7, 3, 5, 2}
    pca = analysis.feature_count_tradeoff([row(feature="PCA Components", n_features=6)])[0]
    assert pca["feature_count_kind"] == "components"


def test_paired_run_inference_requires_predeclared_independent_strict_runs():
    evidence = {
        "Hardware": "CPU",
        "device": "cpu",
        "software_revision": "rev1",
        "features_list": '["a"]',
        "hyperparameters": '{"C": 1}',
    }
    observations = []
    for run, delta in enumerate((0.1, 0.2, 0.3), 1):
        identifiers = dict(split_identity=f"split-{run}", test_identity=f"test-{run}")
        observations.extend(
            [
                row(run, f1=0.5, **identifiers, **evidence),
                row(run, ratio=0.25, f1=0.5 + delta, **identifiers, **evidence),
            ]
        )
    pairs = analysis.analyze_pairs(observations, "Augmentation", "Original", "Augmented 0.25")["pairs"]
    summaries = analysis.paired_configuration_summaries(pairs)
    assert len(summaries) == 1 and summaries[0]["quality"] == "strict"
    assert summaries[0]["mean_delta"] == pytest.approx(0.2)
    assert summaries[0]["sample_sd"] == pytest.approx(0.1)
    descriptive = analysis.paired_run_inference(summaries, alpha=0.05, independent_runs=False)[0]
    assert descriptive["ci_lower"] is None and "not affirmed" in descriptive["inference_state"]
    tested = analysis.paired_run_inference(summaries, alpha=0.05, independent_runs=True)[0]
    assert tested["ci_lower"] == pytest.approx(-0.048413771171954)
    assert tested["ci_upper"] == pytest.approx(0.448413771171954)
    assert tested["effect_dz"] == pytest.approx(2.0)
    assert tested["p_holm"] == tested["p_two_sided"]
    assert tested["holm_significant"] is False
    summaries[0]["environment_by_run"][3]["test_identity"] = "test-2"
    rejected = analysis.paired_run_inference(summaries, alpha=0.05, independent_runs=True)[0]
    assert rejected["p_two_sided"] is None and "distinct test_identity" in rejected["inference_state"]


def test_tolerance_categories_partition_pairs_without_changing_raw_deltas():
    pairs: list[dict[str, float | None]] = [
        {"delta_weighted_f1_score": 0.1, "delta_accuracy": 0.2},
        {"delta_weighted_f1_score": -0.1, "delta_accuracy": -0.2},
        {"delta_weighted_f1_score": 0.1, "delta_accuracy": -0.2},
        {"delta_weighted_f1_score": 0.00001, "delta_accuracy": 0.2},
        {"delta_weighted_f1_score": 0.00001, "delta_accuracy": 0.00002},
        {"delta_weighted_f1_score": None, "delta_accuracy": 0.2},
    ]
    assert analysis.paired_f1_accuracy_categories(pairs, tolerance=0.0001) == {
        "both_improved": 1,
        "both_worsened": 1,
        "mixed": 1,
        "one_unchanged": 1,
        "both_unchanged": 1,
        "missing_metric": 1,
    }
    summary = analysis.paired_summary([dict(pair, experiment_run=1) for pair in pairs], tolerance=0.0001)
    assert summary["n"] == 5 and summary["unchanged"] == 2
    assert pairs[3]["delta_weighted_f1_score"] == 0.00001


def test_relative_change_requires_nonzero_baseline():
    pairs = analysis.analyze_pairs(
        [row(f1=0.0, accuracy=0.5), row(ratio=0.25, f1=0.25, accuracy=0.75)],
        "Augmentation",
        "Original",
        "Augmented 0.25",
    )["pairs"]
    assert len(pairs) == 1
    assert pairs[0]["relative_weighted_f1_score_percent"] is None
    assert pairs[0]["relative_accuracy_percent"] == pytest.approx(50.0)


def test_adjusted_weight_applies_to_all_observed_combined_contrasts():
    observations = [
        row(f1=0.4, accuracy=0.8),
        row(ratio=0.25, f1=0.8, accuracy=0.6),
        row(ratio=0.5, f1=0.9, accuracy=0.5),
    ]
    pair = analysis.analyze_pairs(observations, "Augmentation", "Original", "Augmented 0.25", weight=0.75)["pairs"][0]
    assert pair["baseline_combined"] == pytest.approx(0.5)
    assert pair["candidate_combined"] == pytest.approx(0.75)
    assert pair["delta_combined_pp"] == pytest.approx(25.0)
    triples = analysis.ratio_triples(observations, ("Original", "Augmented 0.25", "Augmented 0.5"), weight=0.75)
    assert len(triples) == 1
    assert triples[0]["combined_score"] == pytest.approx([0.5, 0.75, 0.8])
    assert triples[0]["deltas_combined_score"] == pytest.approx([0.25, 0.3, 0.05])


def test_interaction_matrix_marks_missing_cell_without_zero_imputation():
    observations = [
        row(hp="default", ratio=0, f1=0.5),
        row(hp="optimized", ratio=0, f1=0.6),
        row(hp="default", ratio=0.25, f1=0.7),
    ]
    levels = (("Original", "Augmented 0.25"), ("default", "optimized"))
    # Producer HPO levels include the hyperparameter mode in their label.
    hp_levels = sorted({analysis.level(item, "Hyperparameters") for item in observations})
    levels = (levels[0], (hp_levels[0], hp_levels[1]))
    matrix = analysis.interaction_matrix(observations, ("Augmentation", "Hyperparameters"), levels)
    assert len(matrix) == 4
    assert [item["status"] for item in matrix].count("missing") == 1
    assert all(item["value"] is None for item in matrix if item["status"] == "missing")
    assert analysis.interactions(observations, ("Augmentation", "Hyperparameters"), levels) == []


def test_feature_selection_overlap_uses_actual_original_features_only():
    observations = [
        row(feature="Full Features", features_list='["a", "b", "c", "d"]', n_features=4),
        row(feature="GA Features", features_list='["b", "d"]', n_features=2),
    ]
    candidate = analysis.level(observations[1], "Feature_Selection")
    baseline = analysis.level(observations[0], "Feature_Selection")
    pair = analysis.analyze_pairs(observations, "Feature_Selection", baseline, candidate)["pairs"][0]
    assert pair["feature_count_delta"] == -2
    assert pair["feature_reduction_percent"] == pytest.approx(50)
    assert pair["selected_feature_overlap"] == {
        "common": 2,
        "baseline": 4,
        "candidate": 2,
        "jaccard": 0.5,
    }
    observations[1]["feature_set"] = "PCA Components"
    observations[1]["cache_identity"] = json.dumps(
        ["separate_files", "Original", producer.ORIGINAL, "0", '["DDoS"]', "default", "PCA Components", "LSTM"]
    )
    pca_level = analysis.level(observations[1], "Feature_Selection")
    pca = analysis.analyze_pairs(observations, "Feature_Selection", baseline, pca_level)["pairs"][0]
    assert pca["selected_feature_overlap"] is None


def test_classifier_specific_parameters_are_dependent_on_classifier_choice():
    evidence = {
        "Hardware": "CPU",
        "device": "cpu",
        "split_identity": "split-1",
        "test_identity": "test-1",
        "software_revision": "rev1",
        "features_list": '["a", "b"]',
        "generator_identity": "disabled",
        "augmentation_policy": "disabled",
        "n_samples_train": 100,
    }
    observations = [
        row(model="LSTM", hyperparameters='{"units": 64}', **evidence),
        row(model="Random Forest", hyperparameters='{"n_estimators": 100}', **evidence),
    ]
    baseline, candidate = (analysis.level(item, "Classifiers") for item in observations)
    result = analysis.analyze_pairs(observations, "Classifiers", baseline, candidate)
    assert len(result["pairs"]) == 1
    assert result["pairs"][0]["quality"] == "strict"


def test_holm_adjusts_all_eligible_paired_contrasts_in_one_family():
    environment = {
        run: {
            "Hardware": "CPU",
            "device": "cpu",
            "software_revision": "rev1",
            "split_identity": f"split-{run}",
            "test_identity": f"test-{run}",
        }
        for run in (1, 2, 3)
    }
    summaries = [
        dict(
            quality="strict",
            n=3,
            mean_delta=center,
            sample_sd=0.1,
            environment_variation=[],
            environment_by_run=environment,
        )
        for center in (0.3, 0.15)
    ]
    tested = analysis.paired_run_inference(summaries, alpha=0.05, independent_runs=True)
    assert all(item["p_holm"] >= item["p_two_sided"] for item in tested)
    assert tested[0]["p_holm"] == pytest.approx(min(1, 2 * tested[0]["p_two_sided"]))
    assert tested[1]["p_holm"] >= tested[0]["p_holm"]


def test_trimmed_sensitivity_retains_original_population_and_denominator():
    values = (0.01, 0.02, 0.03, 0.04, 0.9)
    pairs = [{"delta_weighted_f1_score": value} for value in values]
    result = analysis.paired_trimmed_sensitivity(pairs, "weighted_f1_score", 0.2)
    assert result == {
        "valid_pairs": 5,
        "trim_each_tail": 1,
        "retained_pairs": 3,
        "trimmed_mean_delta": pytest.approx(0.03),
    }
    assert [pair["delta_weighted_f1_score"] for pair in pairs] == list(values)


def test_unpaired_average_reverses_the_only_valid_same_run_contrast():
    observations = [
        row(1, f1=0.9),
        row(1, ratio=0.25, f1=0.8),
        row(2, ratio=0.25, f1=0.99),
        row(3, ratio=0.25, f1=0.99),
        row(4, ratio=0.25, f1=0.99),
    ]
    unpaired_baseline = 0.9
    unpaired_candidate = (0.8 + 3 * 0.99) / 4
    assert unpaired_candidate > unpaired_baseline
    result = analysis.analyze_pairs(observations, "Augmentation", "Original", "Augmented 0.25")
    assert len(result["pairs"]) == 1
    assert result["pairs"][0]["delta_weighted_f1_score"] == pytest.approx(-0.1)
    assert len(result["audit"]) == 3


def test_exact_pair_budget_fails_closed_and_narrow_scope_recovers():
    observations = [row(model=model, ratio=ratio) for model in ("LSTM", "Random Forest") for ratio in (0, 0.25)]
    with pytest.raises(ValueError, match="exact context budget"):
        analysis.analyze_pairs(observations, "Augmentation", "Original", "Augmented 0.25", limit=1)
    narrowed = [item for item in observations if item["model_name"] == "LSTM"]
    assert len(analysis.analyze_pairs(narrowed, "Augmentation", "Original", "Augmented 0.25", limit=1)["pairs"]) == 1
