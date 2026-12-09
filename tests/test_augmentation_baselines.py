"""Exact-budget validation comparisons for training-only augmentation controls."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from utils.augmentation_baselines import (
    evaluate_augmentation_baselines,
    random_oversampling,
    synthetic_population_control,
)
from utils.synthetic_utility import LabeledPopulation


@pytest.fixture
def populations():
    real_training = LabeledPopulation(
        np.array([[-3.0], [-2.0], [-1.0], [0.0], [0.2], [1.0]]),
        np.asarray(["majority", "majority", "majority", "majority", "majority", "minority"]),
    )
    real_validation = LabeledPopulation(
        np.array([[-4.0], [0.5], [1.5]]), np.asarray(["majority", "majority", "minority"])
    )
    return real_training, real_validation


def test_random_oversampling_is_deterministic_and_uses_only_real_training_rows(populations):
    real_training, real_validation = populations
    quotas = {"majority": 4, "minority": 8}
    extra = random_oversampling(real_training, quotas, 42)
    repeated = random_oversampling(real_training, quotas, 42)
    np.testing.assert_array_equal(extra.X, repeated.X)
    np.testing.assert_array_equal(extra.y, repeated.y)
    assert dict(zip(*np.unique(extra.y, return_counts=True), strict=True)) == quotas
    original = {(tuple(row), value) for row, value in zip(real_training.X, real_training.y, strict=True)}
    copies = {(tuple(row), value) for row, value in zip(extra.X, extra.y, strict=True)}
    assert copies <= original
    assert not set(extra.X.ravel()).intersection(real_validation.X.ravel())


def test_baselines_share_training_validation_and_classifier_configuration(populations):
    real_training, real_validation = populations
    estimator = LogisticRegression(random_state=42)
    report = evaluate_augmentation_baselines(
        real_training, real_validation, {"minority": 2}, estimators={"logistic": estimator}, seed=7
    )
    assert not hasattr(estimator, "classes_")
    assert report["evaluation_population"] == "real_validation"
    assert report["requested_class_quotas"] == {"minority": 2}
    original, oversampled = report["arms"]["original_only"], report["arms"]["random_oversampling"]
    assert original["real_training_rows"] == oversampled["real_training_rows"] == len(real_training.y)
    assert original["validation_rows"] == oversampled["validation_rows"] == len(real_validation.y)
    assert original["augmented_rows"] == 0
    assert oversampled["augmented_rows"] == 2
    assert "logistic" in original["classifiers"] and "logistic" in oversampled["classifiers"]


def test_historical_and_new_fixed_populations_share_random_oversampling_budget(populations):
    real_training, real_validation = populations
    labels = np.array(["minority", "minority", "majority"])
    legacy = synthetic_population_control(LabeledPopulation(np.array([[0.2], [0.3], [-2.0]]), labels))
    candidate = synthetic_population_control(LabeledPopulation(np.array([[1.2], [1.3], [-2.0]]), labels))
    report = evaluate_augmentation_baselines(
        real_training,
        real_validation,
        {"minority": 2},
        estimators={"logistic": LogisticRegression()},
        generators={"historical_wgan": legacy, "candidate_wgan": candidate},
    )
    assert [arm["augmented_rows"] for arm in report["arms"].values()] == [0, 2, 2, 2]
    with pytest.raises(ValueError, match="cannot supply"):
        legacy(real_training, {"minority": 3}, 42)


def test_oversampling_rejects_unknown_class_and_oversized_budget(populations):
    real_training, real_validation = populations
    with pytest.raises(ValueError, match="classes absent"):
        random_oversampling(real_training, {"unknown": 5}, 42)
    with pytest.raises(ValueError, match="exceed max_training_rows"):
        evaluate_augmentation_baselines(
            real_training,
            real_validation,
            {"minority": 5},
            estimators={"logistic": LogisticRegression()},
            max_training_rows=10,
        )


def test_class_weighting_changes_fit_without_adding_training_rows(populations):
    real_training, real_validation = populations
    report = evaluate_augmentation_baselines(
        real_training,
        real_validation,
        {"minority": 2},
        estimators={"logistic": LogisticRegression()},
        class_weighted=True,
    )
    original = report["arms"]["original_only"]
    weighted = report["arms"]["class_weighted"]
    assert weighted["training_intervention"] == "class_weighting"
    assert weighted["augmented_rows"] == 0
    assert weighted["augmentation_seconds"] == 0
    assert (
        weighted["classifiers"]["logistic"]["training_per_class"]
        == original["classifiers"]["logistic"]["training_per_class"]
    )
    assert weighted["classifiers"]["logistic"]["weighted_f1"] != original["classifiers"]["logistic"]["weighted_f1"]


@pytest.mark.parametrize(
    ("estimator", "error"),
    [
        (LogisticRegression(class_weight="balanced"), "requires an unweighted reference"),
        (KNeighborsClassifier(n_neighbors=1), "does not support sample_weight"),
    ],
)
def test_weighted_baseline_rejects_double_weighting_and_unsupported_models(populations, estimator, error):
    real_training, real_validation = populations
    with pytest.raises(ValueError, match=error):
        evaluate_augmentation_baselines(
            real_training,
            real_validation,
            {"minority": 2},
            estimators={"model": estimator},
            class_weighted=True,
        )
