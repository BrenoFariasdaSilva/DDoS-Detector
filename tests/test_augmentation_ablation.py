"""Statistical contracts for paired validation-only augmentation comparisons."""

import pytest

from utils.augmentation_ablation import AblationRun, summarize_paired_ablations


def benchmark(seed, delta, validation_population="real_validation"):
    return {
        "evaluation_population": validation_population,
        "seed": seed,
        "arms": {
            "original_only": {
                "validation_rows": 100,
                "classifiers": {"classifier": {"weighted_f1": 0.5, "per_class": {"minority": {"f1": 0.4}}}},
            },
            "improvement": {
                "validation_rows": 100,
                "classifiers": {
                    "classifier": {"weighted_f1": 0.5 + delta, "per_class": {"minority": {"f1": 0.4 + delta}}}
                },
            },
        },
    }


def test_repeated_seeds_are_averaged_inside_each_source_unit():
    runs = [AblationRun(0.25, "first", benchmark(seed, 0.3)) for seed in range(10)]
    runs.append(AblationRun(0.25, "second", benchmark(0, -0.1)))
    comparisons = summarize_paired_ablations(runs)["comparisons"]
    result = comparisons[0]["metrics"]["weighted_f1"]
    assert comparisons[0]["source_units"] == 2
    assert result["mean_paired_delta"] == pytest.approx(0.1)
    assert result["bootstrap_95_percent_interval"] is None
    assert result["holm_adjusted_p_value"] is None


def test_independent_units_get_paired_uncertainty_and_multiplicity_adjustment():
    runs = [AblationRun(0.05, f"dataset-{unit}", benchmark(4, 0.25)) for unit in range(6)]
    comparison = summarize_paired_ablations(runs)["comparisons"][0]
    result = comparison["metrics"]["weighted_f1"]
    assert comparison["control_ratio"] == 0
    assert comparison["metrics"]["per_class/minority/f1"]["mean_paired_delta"] == pytest.approx(0.25)
    assert result["bootstrap_95_percent_interval"] == pytest.approx([0.25, 0.25])
    assert result["paired_sign_test_p_value"] == pytest.approx(0.03125)
    assert result["holm_adjusted_p_value"] == pytest.approx(0.0625)


def test_ablation_rejects_incomplete_or_non_validation_pairs():
    non_validation = AblationRun(0.5, "first", benchmark(1, 0, validation_population="test"))
    with pytest.raises(ValueError, match="real validation"):
        summarize_paired_ablations([non_validation])
    valid = AblationRun(0.5, "first", benchmark(1, 0))
    with pytest.raises(ValueError, match="Duplicate ablation"):
        summarize_paired_ablations([valid, valid])
    missing_arm = benchmark(2, 0)
    del missing_arm["arms"]["improvement"]
    with pytest.raises(ValueError, match="missing paired"):
        summarize_paired_ablations([valid, AblationRun(0.5, "first", missing_arm)])
