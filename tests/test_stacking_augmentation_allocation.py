"""Regression tests for alternative class-wise augmentation budgets."""

from fractions import Fraction
from random import Random

import numpy as np
import pytest

from utils.stacking.augmentation_selection import _bounded_apportionment, allocate_policy_quotas
from utils.stacking.synthetic_inputs import select_synthetic_training_indices


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("proportional", {0: 35, 1: 10, 2: 5}),
        ("uniform", {0: 17, 1: 17, 2: 16}),
        ("minority_only", {0: 0, 1: 0, 2: 50}),
        ("inverse_frequency", {0: 4, 1: 15, 2: 31}),
        ("sqrt_inverse_frequency", {0: 9, 1: 17, 2: 24}),
        ("target_count", {0: 0, 1: 23, 2: 27}),
    ],
)
def test_policy_allocates_exact_budget(policy, expected):
    real = {0: 70, 1: 20, 2: 10}
    available = {0: 50, 1: 50, 2: 50, 3: 100}
    assert allocate_policy_quotas(real, available, 0.5, {"policy": policy, "max_synthetic_to_real": 5}) == (
        expected,
        expected,
    )


def test_constraints_shortfall_and_redistribution_are_visible():
    real = {0: 70, 1: 20, 2: 10}
    options = {"policy": "uniform", "min_per_class": 3, "max_per_class": 12, "max_synthetic_to_real": 0.5}
    assert allocate_policy_quotas(real, {0: 3, 2: 2, 3: 50}, 0.5, options) == (
        {0: 12, 1: 10, 2: 5},
        {0: 3, 1: 0, 2: 2},
    )
    assert allocate_policy_quotas(real, {0: 50, 1: 2, 2: 50}, 0.25, {"policy": "uniform"}) == (
        {0: 9, 1: 8, 2: 8},
        {0: 13, 1: 2, 2: 10},
    )


def test_difficulty_and_quality_use_original_class_identity():
    real = {0: 50, 1: 50}
    available = {0: 100, 1: 100}
    labels = ["benign", "attack"]
    validation_f1 = {"attack": 0.1, "benign": 0.9}
    synthetic_quality = {"attack": 0.25, "benign": 1.0}
    options: dict = {"policy": "validation_difficulty", "validation_f1": validation_f1}
    assert allocate_policy_quotas(real, available, 0.5, options, labels)[1] == {0: 5, 1: 45}
    options.update(policy="synthetic_quality", synthetic_quality=synthetic_quality)
    assert allocate_policy_quotas(real, available, 0.5, options, labels)[1] == {0: 40, 1: 10}
    options.update(policy="difficulty_quality")
    assert allocate_policy_quotas(real, available, 0.5, options, labels)[1] == {0: 15, 1: 35}
    synthetic_quality["attack"] = 0
    assert allocate_policy_quotas(real, available, 0.5, options, labels)[1] == {0: 50, 1: 0}
    validation_f1.pop("attack")
    with pytest.raises(ValueError, match="validation_f1 needs a finite score for class 'attack'"):
        allocate_policy_quotas(real, available, 0.5, options, labels)


def test_bulk_highest_averages_matches_rowwise_priority_order():
    rng = Random(42)
    for _ in range(100):
        weights = {key: Fraction(rng.randrange(1, 20), rng.randrange(1, 20)) for key in range(8)}
        caps = {key: rng.randrange(0, 30) for key in weights}
        budget = rng.randrange(0, 150)
        expected = dict.fromkeys(weights, 0)
        for _ in range(min(budget, sum(caps.values()))):
            key = max(
                (key for key in weights if expected[key] < caps[key]),
                key=lambda key: (weights[key] / (expected[key] + 1), -key),
            )
            expected[key] += 1
        assert _bounded_apportionment(weights, caps, budget) == expected


def test_selector_uses_configured_policy_and_reports_actual_distribution(capsys):
    selected = select_synthetic_training_indices(
        np.array([0] * 20 + [1] * 20 + [-1]),
        np.array([0] * 15 + [1] * 5),
        0.5,
        config={"stacking": {"augmentation_allocation": {"policy": "minority_only"}}},
        CONFIG={},
        allocate_synthetic_class_quotas=lambda *_: pytest.fail("Legacy allocator called for minority policy"),
        report_synthetic_class_allocation=lambda *_: pytest.fail("Legacy reporting called for minority policy"),
    )
    assert len(selected) == 5
    assert all(20 <= row < 40 for row in selected)
    report = capsys.readouterr().out
    assert "Budget=10 | Requested=5 | Selected=5" in report
    assert "Class 1: original=5 | requested=5 | available=20 | selected=5" in report
