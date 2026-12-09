"""Verify calibration behavior on analytically distinct classes."""

import numpy as np
import pytest

from utils.synthetic_class_consistency import evaluate_class_consistency, validate_synthetic_class_labels


def test_calibration_detects_confidently_wrong_and_ambiguous_rows():
    validation_scores = np.repeat([[0.9, 0.1], [0.1, 0.9]], repeats=20, axis=0)
    validation_labels = np.repeat(["a", "b"], repeats=20)
    scores = np.array([[0.95, 0.05], [0.05, 0.95], [0.5, 0.5]])
    report = evaluate_class_consistency(["a", "b"], validation_scores, validation_labels, scores, np.repeat("a", 3))
    assert report["classes"]["a"] == {
        "rows": 3,
        "only_assigned_label": 1,
        "ambiguous": 0,
        "confidently_inconsistent": 1,
        "inconsistent_fraction": 1 / 3,
        "no_supported_label": 1,
    }


def test_limited_calibration_cannot_reject_a_rare_assigned_class():
    report = evaluate_class_consistency(
        ["majority", "rare"],
        np.repeat([[0.95, 0.05]], repeats=20, axis=0),
        np.repeat("majority", 20),
        np.array([[0.99, 0.01]]),
        np.array(["rare"]),
    )
    assert report["class_calibration"]["rare"] == {"rows": 0, "resolution_sufficient": False}
    assert report["classes"]["rare"]["confidently_inconsistent"] == 0
    assert report["classes"]["rare"]["ambiguous"] == 1


def test_invalid_label_is_distinct_from_inconsistent_label():
    with pytest.raises(ValueError, match="outside"):
        evaluate_class_consistency(["a"], np.array([[1.0]]), np.array(["a"]), np.array([[1.0]]), np.array(["unknown"]))


def test_real_reference_flags_reversed_synthetic_labels():
    def real(seed):
        rng = np.random.default_rng(seed)
        return np.concatenate((rng.normal(-5, 0.1, (30, 1)), rng.normal(5, 0.1, (30, 1)))), np.repeat(["a", "b"], 30)

    training = real(11)
    calibration = real(12)
    features, labels = real(13)
    matching = validate_synthetic_class_labels(training, calibration, (features, labels))
    reversed_labels = validate_synthetic_class_labels(training, calibration, (features, labels[::-1]))
    assert matching["classes"]["a"]["confidently_inconsistent"] == 0
    assert reversed_labels["classes"]["a"]["confidently_inconsistent"] >= 25
