"""Opt-in HPO models and explicit, validated search-grid overrides."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from classifiers.catalog import MODULES, module_for

# New families are never added to the existing default nine-model HPO schedule.
NEURAL_NAMES = ("FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM")
OPTIONAL_NAMES = (*NEURAL_NAMES, "Extra Trees", "Decision Tree")
DEFAULT_OPTIONAL_GRIDS: dict[str, dict[str, list[int | float | None]]] = {
    **{name: {"learning_rate": [0.0001, 0.001]} for name in NEURAL_NAMES},
    "Extra Trees": {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]},
    "Decision Tree": {"max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 4]},
}
# Device/backend and randomness are experiment-level controls, not trial choices.
# A trial changing them would invalidate the software/device identity contract.
_FIXED_NEURAL_PARAMETERS = {
    "device",
    "allow_device_fallback",
    "random_state",
    "torch_threads",
    "data_loader_workers",
    "mixed_precision",
    "prediction_batch_size",
}


_FIXED_SEQUENCE_PARAMETERS = {
    "chronological_field",
    "group_fields",
    "trusted_sequence_input",
    "sequence_source_row_count",
    "discarded_prefix_rows",
    "mixed_label_windows",
    "skipped_groups",
    "label_strategy",
    "incomplete_window_policy",
    # A trial must not change which window targets are scored or early-stop rows.
    "sequence_length",
    "sequence_stride",
    "minimum_group_length",
    "mixed_label_window_policy",
    "validation_fraction",
}


def grid_override(name: str, estimator: Any, default: dict, config: dict) -> dict:
    """Return an independent ordered grid; reject malformed overrides early."""
    overrides = config.get("hyperparameters_optimization", {}).get("search_grids", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("hyperparameters_optimization.search_grids must be a mapping")
    if name not in overrides:
        return deepcopy(default)
    grid = deepcopy(overrides[name])
    if not isinstance(grid, dict) or not grid:
        raise ValueError(f"{name}: search grid must be a nonempty mapping")
    allowed = estimator.get_params(deep=False)
    for key, values in grid.items():
        if (
            key not in allowed
            or key == "n_jobs"
            or (name in NEURAL_NAMES and key in _FIXED_NEURAL_PARAMETERS)
            or (name == "LSTM" and key in _FIXED_SEQUENCE_PARAMETERS)
        ):
            raise ValueError(f"{name}: unsupported search parameter {key!r}")
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"{name}: search parameter {key!r} needs a nonempty list")
    return grid


def optional_models(enabled, config: dict, jobs: int) -> dict:
    """Lazily construct only requested optional models."""
    result = {}
    for name in OPTIONAL_NAMES:
        if name not in enabled:
            continue
        module = module_for(name)
        if name in NEURAL_NAMES:
            # Use the exact same estimator type and configured model parameters as stacking.
            estimator = module.from_stacking_config(config)
        else:
            params = {"random_state": 42}
            if name == "Extra Trees":
                params["n_jobs"] = jobs
            estimator = module.create(**params)
        result[name] = (estimator, grid_override(name, estimator, DEFAULT_OPTIONAL_GRIDS[name], config))
    return result


def validate_configuration(config: dict) -> None:
    """Validate explicit grid names and reject unknown classifier selections."""
    hpo = config.get("hyperparameters_optimization", {})
    overrides = hpo.get("search_grids", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("hyperparameters_optimization.search_grids must be a mapping")
    invalid = set(overrides) - set(MODULES)
    if invalid:
        raise ValueError(f"Unsupported HPO search grid names: {sorted(invalid)}")
    unknown = set(hpo.get("enabled_models") or ()) - set(MODULES)
    if unknown:
        raise ValueError(f"Unsupported HPO classifiers: {sorted(unknown)}")
