"""Isolated inline and reconciled evidence cases for all eight ablation factors."""

from typing import Any

import pytest

from utils.ablation.matching import FACTORS, _verified, compare, match
from utils.ablation.observations import Result, reconcile
from utils.ablation.readers import Artifact
from utils.stacking.statistics_analysis import AUGMENTED, ORIGINAL


def observation(ratio: float = 0, **changes: Any) -> Result:
    """Use real normalization with no experiment artifacts."""
    values: dict[str, Any] = dict(
        dataset="site",
        model_name="Probe",
        model="Tree",
        classifier_type="Individual",
        execution_mode="separate_files",
        experiment_mode=AUGMENTED if ratio else ORIGINAL,
        augmentation_ratio=ratio,
        data_source=f"TrainingAugmented@{int(100 * ratio)}%" if ratio else "Original",
        hyperparameter_mode="default",
        feature_set="Full Features",
        features_list=["x", "y"],
        hyperparameters={"depth": 3},
        n_samples_test=20,
        n_samples_train=int(100 * (1 + ratio)),
        seed=0,
        experiment_run=4,
        cv_method="split",
        task="custom attack detection",
        classes=["a", "b"],
        accuracy=0.5,
        dataset_sha256="a" * 64,
        train_indices_sha256="b" * 64,
        test_indices_sha256="c" * 64,
    )
    rows, audit = reconcile([Artifact("site", "results.csv", "consolidated", "digest", ((1, values | changes),))])
    assert not audit
    return rows[0]


CASES: dict[str, tuple[dict, dict]] = {
    "feature": ({}, dict(feature_set="subset", features_list=["x"])),
    "hp": ({}, dict(hyperparameter_mode="optimized", hyperparameters={"depth": 4})),
    "augmentation": ({}, dict(ratio=0.25)),
    "classifier": ({}, dict(model="Forest", model_name="Forest")),
    "augmentation_method": (dict(ratio=0.2, augmentation_method="GAN"), dict(ratio=0.2, augmentation_method="SMOTE")),
    "architecture": (dict(architecture="shallow"), dict(architecture="deep")),
    "base_classifiers": (dict(base_classifiers=["a", "b"]), dict(base_classifiers=["a"])),
    "feature_groups": (dict(feature_groups=["x", "y"]), dict(feature_groups=["x"], features_list=["x"])),
}


@pytest.mark.parametrize("factor", FACTORS)
def test_no_contrast_bypasses_membership_or_run_checks(factor: str):
    before, after = CASES[factor]
    left, right = observation(**before), observation(accuracy=0.75, **after)
    pair = compare(left, right, factor, strict=True)
    assert pair.grade == "A" and pair.deltas["accuracy"] == 0.25 and factor in pair.reason
    assert match([left, right], factor, strict=True)[0].grade == "A"
    right.row.update(_run_status="unknown", _run_reason="Ambiguous manifest")
    descriptive = compare(left, right, factor)
    assert descriptive.grade == "B" and descriptive.deltas and "Ambiguous manifest" in descriptive.reason
    assert not compare(left, right, factor, strict=True).deltas and not _verified(right.row)
    right.row.update(_run_status="conflict", _run_reason="Contradictory membership")
    excluded = compare(left, right, factor)
    assert excluded.grade == "D" and not excluded.deltas and excluded.reason == "Contradictory membership"
    assert {item.grade for item in match([left, right], factor)} == {"C", "E"}


@pytest.mark.parametrize(
    "change,why",
    [
        (dict(task="unknown"), "task"),
        (dict(task=False), "task"),
        (dict(seed=None), "seed"),
        (dict(seed=-1), "seed"),
        (dict(seed=2**32), "seed"),
        (dict(seed=False), "seed"),
        (dict(seed="3.1"), "seed"),
        (dict(n_samples_train=None), "n_samples_train"),
        (dict(dataset_sha256="absent"), "dataset_sha256"),
        (dict(train_indices_sha256="0" * 63), "train_indices_sha256"),
        (dict(test_population_sha256="malformed"), "held-out"),
        (dict(classes=["a", "a"]), "vocabulary"),
        (dict(features_list=["x", "x"]), "features"),
    ],
)
def test_incomplete_evidence_remains_descriptive(change, why):
    left, right = observation(**change), observation(0.25, **change)
    right.row.update(_run_status="verified")
    pair = compare(left, right, "augmentation")
    assert pair.grade == "B" and why in pair.reason and pair.deltas
    assert not compare(left, right, "augmentation", strict=True).deltas


@pytest.mark.parametrize(
    "settings",
    [
        "malformed",
        "[]",
        "null",
        "{}",
        '{"depth":1,"depth":2}',
        {"n_jobs": 1},
        {"depth": None},
        {"model": {}},
        {"": 1},
        {"depth": "unknown"},
        {"model__random_state": False},
    ],
)
def test_settings_are_measured_scientific_parameters(settings):
    pair = compare(observation(hyperparameters=settings), observation(0.25, hyperparameters=settings), "augmentation")
    assert pair.grade == "B" and "hyperparameters" in pair.reason


@pytest.mark.parametrize(
    "conflict,why",
    [
        (dict(random_state=4), "seed"),
        (dict(test_indices_sha256="B" * 64), "membership"),
        (dict(test_population_sha256="b" * 64), "membership"),
        (dict(dataset_sha256="b" * 64), "Source"),
    ],
)
def test_internal_conflicts_do_not_support_even_descriptive_effects(conflict, why):
    left, right = observation(**conflict), observation(0.25, **conflict)
    pair = compare(left, right, "augmentation")
    assert pair.grade == "D" and not pair.deltas and why in pair.reason


def test_alternate_holdout_digest_and_zero_seed_are_legitimate():
    evidence: dict[str, Any] = dict(
        seed=None, random_state="0", test_indices_sha256=None, test_population_sha256="d" * 64
    )
    left, right = observation(**evidence), observation(0.25, **evidence)
    right.row.update(_run_status="verified", _run_reason="Unique manifest")
    pair = compare(left, right, "augmentation", strict=True)
    assert pair.grade == "A" and "Unique manifest" in pair.reason


@pytest.mark.parametrize(
    "change",
    [
        dict(n_samples_test=19),
        dict(n_samples_train=130),
        dict(split_seed=3),
        dict(train_indices_sha256="e" * 64),
        dict(task="another"),
        dict(dataset_sha256="f" * 64),
    ],
)
def test_unequal_population_and_control_diagnostics(change):
    pair = compare(observation(), observation(model_name="second", **change), "classifier")
    assert pair.grade == "D" and next(iter(change)) in pair.reason and not pair.deltas


@pytest.mark.parametrize(
    "factor,change", [("hp", dict(hyperparameter_mode="optimized")), ("feature", dict(feature_set="alias"))]
)
def test_a_label_alone_does_not_prove_a_scientific_contrast(factor, change):
    pair = compare(observation(), observation(**change), factor, strict=True)
    assert pair.grade == "B" and not pair.deltas and "recorded change" in pair.reason


def test_training_augmentation_never_reduces_the_original_population():
    full, smaller = observation(), observation(0.2, n_samples_train=99)
    for a, b in ((full, smaller), (smaller, full)):
        result = compare(a, b, "augmentation")
        assert result.grade == "D" and "original population" in result.reason
    result = compare(
        observation(augmentation_method="GAN"), observation(augmentation_method="SMOTE"), "augmentation_method"
    )
    assert result.grade == "D" and not result.deltas


@pytest.mark.parametrize(
    "factor,invalid",
    [
        ("architecture", "unknown"),
        ("augmentation_method", "unknown"),
        ("base_classifiers", ["a", "a"]),
        ("feature_groups", ["y", "x"]),
    ],
)
def test_ambiguous_factor_descriptions_do_not_verify_effects(factor, invalid):
    before, after = CASES[factor]
    pair = compare(observation(**before), observation(**(after | {factor: invalid})), factor, strict=True)
    assert pair.grade == "B" and factor in pair.reason and not pair.deltas


@pytest.mark.parametrize("size", [100, 126, 10000])
def test_impossible_realized_augmentation(size):
    pair = compare(observation(), observation(0.25, n_samples_train=size), "augmentation", strict=True)
    assert pair.grade == "D" and not pair.deltas


def test_alias_alone_does_not_change_the_classifier():
    pair = compare(observation(), observation(model_name="Alias"), "classifier", strict=True)
    assert pair.grade == "B" and not pair.deltas


def test_conflicting_seed_alias_is_not_deduplicated():
    row = observation().row
    rows = ((1, dict(row, split_seed=0)), (2, dict(row, split_seed=4)))
    results, _ = reconcile([Artifact("site", "results.csv", "consolidated", "digest", rows)])
    assert len(results) == 2
    assert {compare(item, observation(0.25), "augmentation").grade for item in results} == {"D"}


@pytest.mark.parametrize("size,grade", [(300, "D"), (150, "A"), (118, "A")])
def test_two_doses_need_a_common_original_training_count(size, grade):
    low, high = observation(0.25, n_samples_train=125), observation(0.5, n_samples_train=size)
    for left, right in ((low, high), (high, low)):
        pair = compare(left, right, "augmentation", strict=True)
        assert pair.grade == grade and bool(pair.deltas) == (grade == "A")
