"""Check scientific controls, direction and eligibility for paired comparisons."""

import pytest

from utils.ablation.matching import compare, match
from utils.ablation.observations import Result, reconcile
from utils.ablation.readers import Artifact
from utils.stacking.statistics_analysis import AUGMENTED, ORIGINAL


def observation(ratio: float = 0.0, **changes) -> Result:
    """Produce a normalized observation without any experimental runtime."""
    row = dict(
        dataset="test",
        model="m",
        model_name="custom",
        classifier_type="Individual",
        execution_mode="separate_files",
        experiment_mode=AUGMENTED if ratio else ORIGINAL,
        augmentation_ratio=ratio,
        data_source=f"TrainingAugmented@{int(ratio * 100)}%" if ratio else "Original",
        hyperparameter_mode="default",
        feature_set="Full Features",
        features_list='["x","y"]',
        hyperparameters='{"depth":3}',
        n_samples_test=40,
        n_samples_train=int(100 * (1 + ratio)),
        seed=5,
        experiment_run=7,
        cv_method="split",
        attack_types_combined='["A","B"]',
        accuracy=0.5,
        training_time_s=8,
        Hardware="system",
    )
    row.update(changes)
    results, audit = reconcile([Artifact("root", "Cache-Results_Run_7.csv", "cache", "digest", ((2, row),))])
    assert not audit
    return results[0]


def test_grade_direction_and_hardware() -> None:
    """Equal counts alone support descriptive deltas only."""
    original = observation()
    candidate = observation(0.375, accuracy=0.75, training_time_s=5, Hardware="different")
    (pair,) = match([candidate, original], "augmentation")
    assert pair.grade == "B" and pair.reference == original.identity
    assert pair.deltas == {"accuracy": 0.25}
    assert not compare(original, candidate, "augmentation", strict=True).deltas
    verified = dict(task="binary", dataset_sha256="a" * 64, train_indices_sha256="b" * 64, test_indices_sha256="c" * 64)
    pair = compare(
        observation(0.0, **verified), observation(0.375, training_time_s=5, **verified), "augmentation", strict=True
    )
    assert pair.grade == "A" and pair.deltas["training_time_s"] == -3


@pytest.mark.parametrize(
    "mismatch",
    [
        {"seed": 6},
        {"task": "different"},
        {"n_samples_test": 39},
        {"partition_identity": "other"},
        {"train_indices_sha256": "a" * 64},
        {"label_mapping": {"x": 0}},
        {"cv_method": "other"},
        {"attack_types_combined": '["A"]'},
        {"model_name": "other"},
        {"features_list": '["y","x"]'},
        {"hyperparameters": '{"depth":5}'},
        {"augmentation_allocation": "other"},
    ],
)
def test_incompatible_context(mismatch) -> None:
    """Changing a non-target control blocks attribution."""
    a, b = observation(), observation(0.25, **mismatch)
    assert compare(a, b, "augmentation").grade == "D"
    assert [p.grade for p in match([a, b], "augmentation")] == ["E", "E"]


def test_one_factor_and_limits() -> None:
    """Allow target-dependent fields and bound the observed comparison count."""
    full = observation(n_features=2)
    subset = observation(n_features=1, feature_set="unseen", features_list='["x"]')
    assert compare(full, subset, "feature").grade == "B"
    rows = [observation(ratio) for ratio in (0.25, 0.5, 0)]
    assert len(match(rows, "augmentation")) == 3
    assert len(match(rows, "augmentation", reference="0.0")) == 2
    with pytest.raises(ValueError, match="budget"):
        match(rows, "augmentation", limit=2)
    assert {p.grade for p in match([full, full, subset], "feature")} == {"D", "E"}
    assert match([observation(cv_method="")], "hp")[0].grade == "C"


def test_strict_mode_requires_consistent_sources_labels_and_model_seeds() -> None:
    """Partition fingerprints cannot replace design, randomization or label evidence."""
    proof = dict(task="binary", dataset_sha256="a" * 64, train_indices_sha256="b" * 64, test_indices_sha256="c" * 64)
    baseline = observation(0.0, **proof)
    invalid = observation(0.25, data_source="Original", **proof)
    assert compare(baseline, invalid, "augmentation", strict=True).grade == "D"
    default = observation(0.0, hyperparameters='{"model":{"random_state":77}}', **proof)
    optimized = observation(
        0.0, hyperparameters='{"model":{"random_state":12}}', hyperparameter_mode="optimized", **proof
    )
    assert compare(default, optimized, "hp", strict=True).grade == "D"
    for missing in ({"task": ""}, {"attack_types_combined": "[]"}):
        context = proof | missing
        contrast = compare(observation(0.0, **context), observation(0.25, **context), "augmentation", strict=True)
        assert contrast.grade == "B" and not contrast.deltas


@pytest.mark.parametrize(
    "mode,labels,grade",
    [("separate_files", '["a","b"]', "A"), ("separate_files", None, "B"), ("combined_files", '["a","b"]', "B")],
)
def test_optional_separate_scope(mode, labels, grade):
    """Only an optional empty attack scope may coexist with independent class evidence."""
    proof = dict(
        task="binary",
        dataset_sha256="a" * 64,
        train_indices_sha256="b" * 64,
        test_indices_sha256="c" * 64,
        execution_mode=mode,
        classes=labels,
        attack_types_combined="[]",
    )
    combined = mode == "combined_files"
    left = observation(0, data_source="Original Combined Files" if combined else "Original", **proof)
    right = observation(0.25, data_source="TrainingAugmented@25%" + ("_CombinedFiles" if combined else ""), **proof)
    contrast = compare(left, right, "augmentation", strict=True)
    assert contrast.grade == grade and bool(contrast.deltas) == (grade == "A")
