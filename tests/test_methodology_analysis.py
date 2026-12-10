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
