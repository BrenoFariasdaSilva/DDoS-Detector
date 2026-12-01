"""Opt-in tabular HPO models and explicit, validated search-grid overrides."""
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from classifiers.catalog import MODULES, module_for

# New families are never added to the existing default nine-model HPO schedule.
NEURAL_NAMES = ("FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder")
OPTIONAL_NAMES = (*NEURAL_NAMES, "Extra Trees", "Decision Tree")
DEFAULT_OPTIONAL_GRIDS = {
    **{name: {"learning_rate": [0.0001, 0.001]} for name in NEURAL_NAMES},
    "Extra Trees": {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]},
    "Decision Tree": {"max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 4]},
}
# Device/backend and randomness are experiment-level controls, not trial choices.
# A trial changing them would invalidate the software/device identity contract.
_FIXED_NEURAL_PARAMETERS = {
    "device", "allow_device_fallback", "random_state", "torch_threads",
    "data_loader_workers", "mixed_precision", "prediction_batch_size",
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
        if (key not in allowed or key == "n_jobs"
                or (name in NEURAL_NAMES and key in _FIXED_NEURAL_PARAMETERS)):
            raise ValueError(f"{name}: unsupported search parameter {key!r}")
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"{name}: search parameter {key!r} needs a nonempty list")
    return grid


def optional_models(enabled, config: dict, jobs: int) -> dict:
    """Lazily construct only requested optional models; keep LSTM fail-closed."""
    if "LSTM" in enabled:
        raise ValueError(
            "LSTM requires sequence-aware folds and provenance; row-based HPO is unsupported. "
            "Use stacking's verified sequence path instead."
        )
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
    """Validate explicit grid names and refuse row-based sequence HPO early."""
    hpo = config.get("hyperparameters_optimization", {})
    overrides = hpo.get("search_grids", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("hyperparameters_optimization.search_grids must be a mapping")
    invalid = set(overrides) - (set(MODULES) - {"LSTM"})
    if invalid:
        raise ValueError(f"Unsupported HPO search grid names: {sorted(invalid)}")
    if "LSTM" in (hpo.get("enabled_models") or ()):
        raise ValueError("LSTM requires sequence-aware folds and provenance")
