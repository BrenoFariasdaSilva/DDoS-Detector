"""Class-conditional calibration of synthetic label consistency."""

from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def validate_synthetic_class_labels(
    real_training: tuple[np.ndarray, np.ndarray],
    real_calibration: tuple[np.ndarray, np.ndarray],
    synthetic: tuple[np.ndarray, np.ndarray],
    *,
    alpha: float = 0.05,
    seed: int = 42,
    workers: int = 1,
) -> dict:
    """Fit a class-balanced reference model on real training observations and calibrate separately."""
    matrices = [training[0] for training in (real_training, real_calibration, synthetic)]
    widths = {matrix.shape[1] for matrix in matrices if matrix.ndim == 2 and len(matrix)}
    if len(widths) != 1 or workers < 1 or not 0 <= seed < 2**32:
        raise ValueError("Provide aligned nonempty feature matrices, a valid seed, and positive workers")
    for matrix, labels in (real_training, real_calibration, synthetic):
        if matrix.ndim != 2 or not len(matrix) or labels.shape != (len(matrix),) or not np.isfinite(matrix).all():
            raise ValueError("Class consistency requires finite observation matrices and aligned labels")
    if len(np.unique(real_training[1])) < 2:
        raise ValueError("Class consistency requires at least two real training classes")
    reference = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", random_state=seed, max_iter=500)
    )
    with threadpool_limits(limits=workers):
        reference.fit(*real_training)
        real_scores = reference.predict_proba(real_calibration[0])
        synthetic_scores = reference.predict_proba(synthetic[0])
    return evaluate_class_consistency(
        reference.classes_.tolist(), real_scores, real_calibration[1], synthetic_scores, synthetic[1], alpha=alpha
    )


def evaluate_class_consistency(
    class_names: Sequence[str],
    real_probabilities: np.ndarray,
    real_labels: np.ndarray,
    synthetic_probabilities: np.ndarray,
    synthetic_labels: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict:
    """Calibrate class-wise prediction sets on independent real validation scores.

    Membership reflects compatibility with the reference classifier and its real
    validation data. A small class with inadequate calibration support remains
    eligible for every row.
    """
    names = list(class_names)
    if not names or len(set(names)) != len(names) or not 0 < alpha < 1:
        raise ValueError("Require distinct classifier classes and an alpha strictly between 0 and 1")
    for matrix, labels in ((real_probabilities, real_labels), (synthetic_probabilities, synthetic_labels)):
        if matrix.ndim != 2 or labels.ndim != 1 or matrix.shape != (len(labels), len(names)):
            raise ValueError("Probability rows, labels, and class names must align")
        if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
            raise ValueError("Class consistency requires finite probabilities in [0, 1]")
        if not np.allclose(matrix.sum(axis=1), 1):
            raise ValueError("Class probabilities must sum to one")
        if not np.isin(labels, names).all():
            raise ValueError("Class consistency received a label outside the classifier's known classes")
    report: dict = {"alpha": alpha, "class_calibration": {}, "classes": {}}
    included = np.ones(synthetic_probabilities.shape, dtype=bool)
    calibrated = np.zeros(len(names), dtype=bool)
    for index, name in enumerate(names):
        calibration = np.sort(real_probabilities[real_labels == name, index])
        resolution_sufficient = 1 / (len(calibration) + 1) <= alpha
        report["class_calibration"][name] = {
            "rows": len(calibration),
            "resolution_sufficient": resolution_sufficient,
        }
        if resolution_sufficient:
            calibrated[index] = True
            count = np.searchsorted(calibration, synthetic_probabilities[:, index], side="right")
            included[:, index] = (1 + count) / (len(calibration) + 1) > alpha
    set_sizes = included.sum(axis=1)
    calibrated_set_sizes = included[:, calibrated].sum(axis=1)
    for index, name in enumerate(names):
        rows = synthetic_labels == name
        own_label_included = included[rows, index]
        alternatives = set_sizes[rows] - own_label_included
        total = int(rows.sum())
        inconsistent = int((~own_label_included & (alternatives == 1) & (calibrated_set_sizes[rows] == 1)).sum())
        report["classes"][name] = {
            "rows": total,
            "only_assigned_label": int((own_label_included & (alternatives == 0)).sum()),
            "ambiguous": int((set_sizes[rows] > 1).sum()),
            "confidently_inconsistent": inconsistent,
            "inconsistent_fraction": inconsistent / total if total else None,
            "no_supported_label": int((set_sizes[rows] == 0).sum()),
        }
    return report
