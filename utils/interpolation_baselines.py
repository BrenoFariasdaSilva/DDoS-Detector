"""Optional SMOTE and SMOTENC controls for explicitly typed flow features."""

from collections.abc import Callable, Mapping
from importlib import import_module

import numpy as np
from sklearn.preprocessing import StandardScaler

from utils.augmentation_baselines import BaselineGenerator, _validate_quotas
from utils.synthetic_utility import LabeledPopulation

FlowValidator = Callable[[LabeledPopulation], np.ndarray]


def validate_generated_rows(population: LabeledPopulation, validate_rows: FlowValidator) -> None:
    """Require finite outputs and a positive domain validation result for every generated row."""
    if not np.isfinite(population.X).all():
        raise ValueError("Augmentation control produced a non-finite feature value")
    valid = np.asarray(validate_rows(population))
    if valid.shape != (len(population.y),) or valid.dtype != np.dtype(bool):
        raise ValueError("The domain validator must return one boolean result per generated row")
    if not valid.all():
        raise ValueError(f"The domain validator rejected {np.count_nonzero(~valid)} generated rows")


def make_smote_control(
    *,
    continuous_columns: tuple[int, ...],
    categorical_columns: tuple[int, ...] = (),
    validate_rows: FlowValidator,
    k_neighbors: int = 5,
) -> BaselineGenerator:
    """Use SMOTE for continuous-only schemas and SMOTENC for numeric-coded mixed schemas."""
    if not continuous_columns or type(k_neighbors) is not int or k_neighbors < 1:
        raise ValueError("SMOTE requires at least one continuous column and a positive neighbor count")
    declared = continuous_columns + categorical_columns
    if len(set(declared)) != len(declared) or any(type(index) is not int or index < 0 for index in declared):
        raise ValueError("Provide distinct nonnegative positional indices for the feature types")

    def generate(training: LabeledPopulation, quotas: Mapping[str, int], seed: int) -> LabeledPopulation:
        values = np.asarray(training.X, dtype=np.float64)
        labels = np.asarray(training.y)
        if values.ndim != 2 or sorted(declared) != list(range(values.shape[1])):
            raise ValueError("Declare every input feature as interpolation-safe continuous or categorical")
        quotas_by_class = _validate_quotas(labels, quotas)
        classes, counts = np.unique(labels, return_counts=True)
        observed = {label: int(count) for label, count in zip(classes, counts, strict=True)}
        targets = {
            label: count + quotas_by_class[str(label)]
            for label, count in observed.items()
            if str(label) in quotas_by_class
        }
        neighbors = min(k_neighbors, *(observed[label] - 1 for label in targets))
        if neighbors < 1:
            raise ValueError("SMOTE and SMOTENC require two real rows in every class being augmented")
        try:
            over_sampling = import_module("imblearn.over_sampling")
        except ModuleNotFoundError as exc:
            if exc.name != "imblearn":
                raise
            raise ImportError("Install optional imbalanced-learn to use SMOTE or SMOTENC") from exc
        options = {"sampling_strategy": targets, "random_state": seed, "k_neighbors": neighbors}
        sampler = (
            over_sampling.SMOTENC(categorical_features=list(categorical_columns), **options)
            if categorical_columns
            else over_sampling.SMOTE(**options)
        )
        distance_values = values.copy()
        scaler = StandardScaler()
        distance_values[:, continuous_columns] = scaler.fit_transform(values[:, continuous_columns])
        resampled_values, resampled_labels = sampler.fit_resample(distance_values, labels)
        if not np.array_equal(resampled_values[: len(labels)], distance_values) or not np.array_equal(
            resampled_labels[: len(labels)], labels
        ):
            raise RuntimeError("The optional SMOTE implementation did not preserve the original row prefix")
        added = resampled_values[len(labels) :].copy()
        added[:, continuous_columns] = scaler.inverse_transform(added[:, continuous_columns])
        result = LabeledPopulation(added, resampled_labels[len(labels) :])
        validate_generated_rows(result, validate_rows)
        return result

    return generate
