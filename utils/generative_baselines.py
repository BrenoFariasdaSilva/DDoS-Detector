"""Opt-in CTGAN and TVAE validation controls with class-wise training."""

from collections.abc import Mapping
from importlib import import_module
from math import lcm

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from utils.augmentation_baselines import BaselineGenerator, _validate_quotas
from utils.interpolation_baselines import FlowValidator, validate_generated_rows
from utils.synthetic_utility import LabeledPopulation


def make_tabular_generator_control(
    model: str,
    *,
    categorical_columns: tuple[int, ...],
    validate_rows: FlowValidator,
    epochs: int = 20,
    batch_size: int = 64,
    ctgan_pac: int = 2,
) -> BaselineGenerator:
    """Fit one seeded CPU model per requested class and require exact validated outputs."""
    if model not in ("ctgan", "tvae"):
        raise ValueError("Generator control must be 'ctgan' or 'tvae'")
    if any(type(value) is not int or value < 1 for value in (epochs, batch_size, ctgan_pac)):
        raise ValueError("Generator epochs, batch size, and CTGAN packing must be positive integers")
    if len(set(categorical_columns)) != len(categorical_columns) or any(
        type(index) is not int or index < 0 for index in categorical_columns
    ):
        raise ValueError("Categorical columns must be distinct nonnegative positional indices")
    batch_unit = lcm(2, ctgan_pac) if model == "ctgan" else 1
    if batch_size < max(batch_unit, 2):
        raise ValueError("Configured batch size is smaller than the minimum for this generator")

    def generate(training: LabeledPopulation, quotas: Mapping[str, int], seed: int) -> LabeledPopulation:
        values, labels = np.asarray(training.X), np.asarray(training.y)
        if values.ndim != 2 or any(index >= values.shape[1] for index in categorical_columns):
            raise ValueError("Categorical columns do not match the generator input schema")
        if not np.isfinite(values).all():
            raise ValueError("Generator controls require finite numeric features with encoded categories")
        quotas_by_class = _validate_quotas(labels, quotas)
        try:
            backend = import_module("ctgan")
        except ModuleNotFoundError as exc:
            if exc.name != "ctgan":
                raise
            raise ImportError("Install optional ctgan to use the CTGAN or TVAE generator control") from exc
        column_names = [f"feature_{index}" for index in range(values.shape[1])]
        discrete_names = [column_names[index] for index in categorical_columns]
        generator_class = backend.CTGAN if model == "ctgan" else backend.TVAE
        random = np.random.default_rng(seed)
        generated_data, generated_labels = [], []
        for label in np.unique(labels):
            if str(label) not in quotas_by_class:
                continue
            rows = values[labels == label]
            native_batch_size = min(len(rows), batch_size) // batch_unit * batch_unit
            if native_batch_size < 2:
                raise ValueError(f"Class {label!r} has insufficient real training rows for {model.upper()}")
            options = {"pac": ctgan_pac} if model == "ctgan" else {}
            synthesizer = generator_class(epochs=epochs, batch_size=native_batch_size, enable_gpu=False, **options)
            synthesizer.set_random_state(int(random.integers(2**32)))
            quota = quotas_by_class[str(label)]
            with threadpool_limits(limits=1):
                synthesizer.fit(pd.DataFrame(rows, columns=column_names), discrete_columns=discrete_names)
                samples = synthesizer.sample(quota)
            generated_data.append(samples.loc[:, column_names].to_numpy(dtype=np.float64))
            generated_labels.append(np.repeat(label, quota))
        result = LabeledPopulation(np.concatenate(generated_data), np.concatenate(generated_labels))
        validate_generated_rows(result, validate_rows)
        return result

    return generate
