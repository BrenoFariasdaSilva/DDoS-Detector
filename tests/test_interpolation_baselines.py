"""Contracts for optional continuous and mixed-type interpolation controls."""

import numpy as np
import pytest

from utils.interpolation_baselines import make_smote_control
from utils.synthetic_utility import LabeledPopulation


def test_interpolation_requires_a_complete_feature_declaration_and_real_neighbors():
    training = LabeledPopulation(np.array([[0, 0], [1, 1], [2, 1]]), np.array([0, 0, 1]))
    make_control = make_smote_control(continuous_columns=(0,), validate_rows=lambda batch: batch.y >= 0)
    with pytest.raises(ValueError, match="Declare every input feature"):
        make_control(training, {"1": 3}, 42)
    make_control = make_smote_control(
        continuous_columns=(0,), categorical_columns=(1,), validate_rows=lambda batch: batch.y >= 0
    )
    with pytest.raises(ValueError, match="two real rows"):
        make_control(training, {"1": 3}, 42)


@pytest.mark.parametrize("mixed", [False, True])
def test_optional_imblearn_interpolates_only_continuous_values(mixed):
    pytest.importorskip("imblearn", reason="Optional imbalanced-learn interpolation backend")
    values = np.array([[0, 0], [1, 0], [2, 0], [8, 1], [9, 2], [10, 2]], dtype=np.float64)
    continuous, categorical = ((0,), (1,)) if mixed else ((0, 1), ())
    if not mixed:
        values[3:, 1] = [2.0, 4.0, 6.0]
    training = LabeledPopulation(values, np.array([0, 0, 0, 1, 1, 1]))

    def validate(batch):
        return (batch.X[:, 0] >= 8) & (batch.X[:, 0] <= 10) & (batch.X[:, 1] >= 1)

    make_control = make_smote_control(
        continuous_columns=continuous, categorical_columns=categorical, validate_rows=validate
    )
    extra = make_control(training, {"1": 7}, 7)
    assert extra.X.shape == (7, 2)
    assert np.all(extra.y == 1)
    np.testing.assert_array_equal(extra.X, make_control(training, {"1": 7}, 7).X)
    assert np.any(~np.isin(extra.X[:, 0], [8, 9, 10]))
    if mixed:
        assert set(extra.X[:, 1]) <= {1, 2}
    else:
        assert np.any(~np.isin(extra.X[:, 1], [2, 4, 6]))

    rejecting_control = make_smote_control(
        continuous_columns=continuous,
        categorical_columns=categorical,
        validate_rows=lambda batch: batch.X[:, 0] < 0,
    )
    with pytest.raises(ValueError, match="domain validator rejected 7 generated rows"):
        rejecting_control(training, {"1": 7}, 7)
