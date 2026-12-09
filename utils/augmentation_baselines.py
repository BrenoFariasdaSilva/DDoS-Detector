"""Controlled augmentation comparisons on a fixed real validation population."""

from collections.abc import Callable, Mapping
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.utils.class_weight import compute_sample_weight

from utils.synthetic_utility import LabeledPopulation, evaluate_classifier_validation

BaselineGenerator = Callable[[LabeledPopulation, Mapping[str, int], int], LabeledPopulation]


def _validate_quotas(y: np.ndarray, quotas: Mapping[str, int]) -> dict[str, int]:
    classes = {str(label) for label in np.unique(y)}
    if not quotas or not any(quotas.values()):
        raise ValueError("Specify a positive augmentation quota for at least one class")
    if unknown := set(quotas) - classes:
        raise ValueError(f"Augmentation quotas include classes absent from the real training data: {sorted(unknown)}")
    if any(type(count) is not int or count < 0 for count in quotas.values()):
        raise ValueError("Augmentation quotas must be nonnegative integers")
    return {label: count for label, count in sorted(quotas.items()) if count}


def random_oversampling(training: LabeledPopulation, quotas: Mapping[str, int], seed: int) -> LabeledPopulation:
    """Draw exact extra class counts with replacement from the existing real training population."""
    y = np.asarray(training.y)
    counts = _validate_quotas(y, quotas)
    rng = np.random.default_rng(seed)
    rows = np.concatenate(
        [
            rng.choice(np.flatnonzero(y == label), size=counts[str(label)], replace=True)
            for label in np.unique(y)
            if str(label) in counts
        ]
    )
    return LabeledPopulation(np.asarray(training.X)[rows], y[rows])


def synthetic_population_control(population: LabeledPopulation) -> BaselineGenerator:
    """Adapt a validated fixed population to the exact row budget of a comparison."""

    def draw(training: LabeledPopulation, quotas: Mapping[str, int], seed: int) -> LabeledPopulation:
        counts = _validate_quotas(np.asarray(training.y), quotas)
        labels = np.asarray(population.y)
        generator = np.random.default_rng(seed)
        rows = []
        for label, quota in counts.items():
            candidates = np.flatnonzero(labels.astype(str) == label)
            if len(candidates) < quota:
                raise ValueError(f"Fixed population cannot supply the requested quota for class {label!r}")
            rows.append(generator.choice(candidates, size=quota, replace=False))
        positions = np.concatenate(rows)
        return LabeledPopulation(np.asarray(population.X)[positions], labels[positions])

    return draw


def evaluate_augmentation_baselines(
    real_training: LabeledPopulation,
    real_validation: LabeledPopulation,
    quotas: Mapping[str, int],
    *,
    estimators: Mapping[str, Any],
    generators: Mapping[str, BaselineGenerator] | None = None,
    class_weighted: bool = False,
    seed: int = 42,
    workers: int = 1,
    max_training_rows: int = 100_000,
) -> dict:
    """Compare original-only training, random oversampling, and supplied controls at fixed class quotas."""
    labels = np.asarray(real_training.y)
    counts = _validate_quotas(labels, quotas)
    if len(labels) + sum(counts.values()) > max_training_rows:
        raise ValueError("The real training and requested augmentation rows exceed max_training_rows")
    if generators and ({"original_only", "random_oversampling", "class_weighted"} & generators.keys()):
        raise ValueError("Augmentation generators cannot replace the built-in benchmark arms")
    if not estimators:
        raise ValueError("Specify at least one classifier for the augmentation comparison")
    if class_weighted:
        for name, model in estimators.items():
            if any(
                value not in (None, "none")
                for key, value in model.get_params().items()
                if key.rsplit("__", 1)[-1] == "class_weight"
            ):
                raise ValueError(f"Class weighting requires an unweighted reference estimator for {name!r}")
        weights = compute_sample_weight("balanced", labels)
    else:
        weights = None
    classes = np.unique(labels)
    report: dict[str, Any] = {
        "schema_version": 1,
        "evaluation_population": "real_validation",
        "seed": seed,
        "requested_class_quotas": counts,
        "arms": {},
    }
    arms: dict[str, BaselineGenerator | None] = {"original_only": None, "random_oversampling": random_oversampling}
    if class_weighted:
        arms["class_weighted"] = None
    arms.update(generators or {})
    for arm, generate in arms.items():
        added_rows, augmentation_seconds = 0, 0.0
        training = real_training
        if generate is not None:
            started = perf_counter()
            extra = generate(real_training, counts, seed)
            extra_classes, extra_counts = np.unique(extra.y, return_counts=True)
            actual = {str(label): int(count) for label, count in zip(extra_classes, extra_counts, strict=True)}
            if actual != counts:
                raise ValueError(f"Benchmark arm {arm!r} produced different class counts from its requested quotas")
            training = LabeledPopulation(
                np.concatenate((np.asarray(real_training.X), extra.X)),
                np.concatenate((labels, extra.y)),
            )
            added_rows = len(extra.y)
            augmentation_seconds = perf_counter() - started
        started = perf_counter()
        metrics = {
            name: evaluate_classifier_validation(
                model,
                training,
                real_validation,
                classes=classes,
                seed=seed,
                workers=workers,
                sample_weight=weights if arm == "class_weighted" else None,
            )
            for name, model in estimators.items()
        }
        report["arms"][arm] = {
            "real_training_rows": len(labels),
            "augmented_rows": added_rows,
            "training_intervention": (
                "class_weighting" if arm == "class_weighted" else "row_augmentation" if generate else "none"
            ),
            "validation_rows": len(real_validation.y),
            "augmentation_seconds": augmentation_seconds,
            "training_and_evaluation_seconds": perf_counter() - started,
            "classifiers": metrics,
        }
    return report
