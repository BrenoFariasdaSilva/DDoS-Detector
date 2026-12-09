"""Regression tests for monotone budgets and stable nested candidate selection."""

import argparse
from fractions import Fraction
import math

import numpy as np
import pytest

from utils.stacking.augmentation_selection import (
    ALLOCATION_POLICIES,
    NESTED_SELECTION,
    allocate_synthetic_class_quotas,
)
from utils.stacking.cli_config import apply_execution_overrides, register_pipeline_options
from utils.stacking.nested_augmentation import candidate_class_counts, select_nested_positions
from utils.stacking.synthetic_inputs import select_synthetic_training_indices

RATIOS = (0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 1.0)


def _select(candidate, real, ratio, **stacking):
    return select_synthetic_training_indices(
        candidate,
        real,
        ratio,
        config={"stacking": stacking},
        CONFIG={},
        allocate_synthetic_class_quotas=lambda *args: allocate_synthetic_class_quotas(
            *args, Fraction=Fraction, math=math
        ),
        report_synthetic_class_allocation=lambda *_: None,
    )


@pytest.mark.parametrize("policy", ALLOCATION_POLICIES)
def test_augmentation_ratios_are_nested_with_imbalanced_and_limited_supply(policy):
    real = np.repeat([0, 1, 2], [120, 55, 25])
    candidate = np.repeat([0, 1, 2, 3, -1], [108, 30, 22, 42, 17])
    options = {"policy": policy}
    if policy != "proportional":
        options.update(
            min_per_class=3,
            max_per_class=50,
            max_synthetic_to_real=1.5,
            validation_f1={"0": 0.8, "1": 0.6, "2": 0.75},
            synthetic_quality={"0": 0.9, "1": 0.8, "2": 0.7},
        )
    previous: set[int] = set()
    for ratio in RATIOS:
        rows = _select(candidate, real, ratio, augmentation_selection=NESTED_SELECTION, augmentation_allocation=options)
        assert previous.issubset(rows)
        assert len(set(rows)) == len(rows)
        assert set(candidate[rows]) <= {0, 1, 2}
        previous = set(rows)
    if policy == "proportional":
        assert len(previous) == round(Fraction(30, 55) * len(real))


def test_nested_selection_is_chunk_invariant_and_seeded():
    labels = np.random.default_rng(42).integers(-1, 3, size=1000)
    quotas = {0: 2, 1: 100, 2: 75}
    first = select_nested_positions(labels, quotas, 42, block_rows=37)
    np.testing.assert_array_equal(first, select_nested_positions(labels, quotas, 42, block_rows=9))
    np.testing.assert_array_equal(first, select_nested_positions(labels, quotas, 42, block_rows=1000))
    assert not np.array_equal(first, select_nested_positions(labels, quotas, 43, block_rows=37))
    assert candidate_class_counts(labels, [0, 1, 2], block_rows=37) == {
        key: np.count_nonzero(labels == key) for key in quotas
    }


def test_legacy_selection_keeps_known_row_positions_and_ratio_contract():
    real = np.repeat([0, 1], [40, 20])
    candidate = np.repeat([0, 1, 2], [50, 25, 6])
    expected = np.concatenate(
        [
            np.sort(np.random.default_rng(292).choice(np.arange(50), size=10, replace=False)),
            np.sort(np.random.default_rng(293).choice(np.arange(50, 75), size=5, replace=False)),
        ]
    )
    np.testing.assert_array_equal(_select(candidate, real, 0.25), expected)
    with pytest.raises(ValueError, match="Unsupported training augmentation ratio for legacy"):
        _select(candidate, real, 0.05)


def test_cli_selection_overrides_yaml_only_when_present():
    parser = argparse.ArgumentParser()
    register_pipeline_options(parser, None, None)
    config: dict = {"execution": {}, "stacking": {"augmentation_selection": "legacy"}}
    apply_execution_overrides(config, parser.parse_args([]))
    assert config["stacking"]["augmentation_selection"] == "legacy"
    apply_execution_overrides(config, parser.parse_args(["--augmentation-selection", NESTED_SELECTION]))
    assert config["stacking"]["augmentation_selection"] == NESTED_SELECTION
