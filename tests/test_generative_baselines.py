"""Bounded optional neural controls on independently interpretable tabular fixtures."""

import numpy as np
import pytest

from utils.generative_baselines import make_tabular_generator_control
from utils.synthetic_utility import LabeledPopulation


@pytest.mark.parametrize("model", ["ctgan", "tvae"])
def test_seeded_optional_model_returns_exact_validated_labeled_rows(model):
    pytest.importorskip("ctgan", reason="Optional CTGAN and TVAE backend")
    rows = np.column_stack((np.linspace(1, 3, 32), np.tile([0, 1], 16)))
    training = LabeledPopulation(rows, np.repeat(["first", "second"], 16))

    def validate(batch):
        return np.isin(batch.X[:, 1], [0, 1])

    make_control = make_tabular_generator_control(
        model, categorical_columns=(1,), epochs=1, batch_size=8, validate_rows=validate
    )
    quotas = {"second": 5, "first": 3}
    first = make_control(training, quotas, 7)
    repeated = make_control(training, quotas, 7)
    assert first.X.shape == (8, 2)
    np.testing.assert_array_equal(first.y, np.repeat(["first", "second"], [3, 5]))
    np.testing.assert_array_equal(first.X[:, 1], repeated.X[:, 1])
    np.testing.assert_allclose(first.X[:, 0], repeated.X[:, 0], rtol=1e-6, atol=1e-6)
    assert set(first.X[:, 1]) <= {0, 1}
    assert not np.allclose(first.X, make_control(training, quotas, 8).X, rtol=1e-6, atol=1e-6)

    rejecting_control = make_tabular_generator_control(
        model, categorical_columns=(1,), epochs=1, batch_size=8, validate_rows=lambda batch: batch.y == "absent"
    )
    with pytest.raises(ValueError, match="domain validator rejected 8 generated rows"):
        rejecting_control(training, quotas, 7)


def test_optional_model_parameters_validated_before_backend_import():
    with pytest.raises(ValueError, match="Generator control must be"):
        make_tabular_generator_control("unknown", categorical_columns=(0,), validate_rows=lambda batch: batch.y == 0)
    with pytest.raises(ValueError, match="smaller than the minimum"):
        make_tabular_generator_control(
            "ctgan", categorical_columns=(), validate_rows=lambda batch: batch.y == 0, ctgan_pac=8, batch_size=4
        )
