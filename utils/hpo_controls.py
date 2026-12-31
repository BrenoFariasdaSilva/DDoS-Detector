"""Opt-in classifier scheduling controls for manual HPO."""

import argparse
from collections.abc import Iterable, Mapping
from functools import partial
import re
from typing import Any

from classifiers.catalog import MODULES

_WORKERS = "classifier_workers"
_CPU = "classifier_cpu_budget"
_THREADS = "classifier_threads"
_OVERRIDES = "classifier_threads_by_model"
_TRIALS = "trial_workers_by_model"
MAP_FIELDS = (_OVERRIDES, _TRIALS)
_MEMORY = "classifier_memory_budget_mb"
_HELP = {
    _WORKERS: "Maximum simultaneous classifiers (default 1, -1 automatic)",
    _CPU: "Total logical CPU slots (-1 all usable, -2 leave one free when possible)",
    _THREADS: "Slots per classifier (-1 shared dynamically, the default with concurrency)",
    _MEMORY: "Estimated total memory ceiling in MiB (positive integer)",
}
_ADAPTIVE = "adaptive_trials"
FIELDS = frozenset(_HELP).union(MAP_FIELDS, {_ADAPTIVE})
_ALIASES = {
    "Random Forest": ("rf",),
    "SVM": ("support_vector_machine",),
    "KNN": ("k_nearest_neighbors",),
    "MLP (Neural Net)": ("neural_net",),
    "XGBoost": ("xgb",),
    "LightGBM": ("lgbm",),
    "Extra Trees": ("extra_trees_classifier",),
}


def _count(key: str, value: Any) -> int:
    """Reject bool, null, fractions and sentinels outside the field's domain."""
    if key == _TRIALS and (type(value) is not int or value < 1):
        raise ValueError(f"{key} requires a positive integer")
    minimum = -2 if key == _CPU else 1 if key == _MEMORY else -1
    if type(value) is not int or value == 0 or value < minimum:
        raise ValueError(f"Invalid {key} value {value!r}. {_HELP.get(key, _HELP[_THREADS])}")
    return value


def _parse_count(key: str, raw: str) -> int:
    if not re.fullmatch(r"-?[0-9]+", raw):
        raise ValueError(f"{key} requires an integer")
    return _count(key, int(raw))


def _parse_override(field: str, raw: str) -> tuple[str, int]:
    """Parse a single model assignment using its own scheduling limits."""
    name, _, count = raw.partition("=")
    if not name.strip():
        raise ValueError("Expected MODEL=COUNT")
    try:
        return name.strip(), _parse_count(field, count.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Keep CLI absence distinct from every explicit setting."""
    group = parser.add_argument_group("HPO classifier scheduling")
    for key, help_text in _HELP.items():
        group.add_argument("--" + key.replace("_", "-"), type=partial(_parse_count, key), help=help_text)
    group.add_argument(
        "--adaptive-trials",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable rolling replenishment for managed CPU trial limits above one. "
            "Adapt memory estimates for Logistic Regression, Gradient Boosting and MLP. "
            "Default off. Last flag wins over hyperparameters_optimization.execution.adaptive_trials. "
            "Requires --trial-workers-by-model or equivalent YAML limits."
        ),
    )
    group.add_argument(
        "--trial-workers-by-model",
        type=partial(_parse_override, _TRIALS),
        action="append",
        metavar="MODEL=COUNT",
        help=(
            "Enable managed HPO and cap concurrent trials for one enabled CPU classifier. "
            "Repeat once per model, e.g. logistic_regression=4. Positive integers only. "
            "Overrides execution.trial_workers_by_model by name. Default one in managed mode. "
            "Subject to CPU and memory leases. Each parallel fit uses one job. Torch requires one trial."
        ),
    )
    group.add_argument(
        "--classifier-threads-by-model",
        type=partial(_parse_override, _OVERRIDES),
        action="append",
        metavar="MODEL=COUNT",
        help="Override one classifier with a positive slot request or -1 for dynamic sharing (repeatable)",
    )


def _normalize(name: str) -> str:
    return re.sub(r"[\s_()\-]", "", name.casefold())


def _canonical(name: str) -> str:
    token = _normalize(name) if isinstance(name, str) else ""
    matches = [
        model
        for model, module in MODULES.items()
        if token and any(_normalize(alias) == token for alias in (model, module, *_ALIASES.get(model, ())))
    ]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous HPO classifier: {name!r}")
    return matches[0]


def _overrides(entries: Iterable[tuple[str, int]], field: str = _OVERRIDES) -> dict[str, int]:
    """Resolve names once per layer and reject duplicate aliases or invalid trial counts."""
    result = {}
    for key, count in entries:
        model = _canonical(key)
        if model in result:
            raise ValueError(f"Duplicate {field} entry for {model}")
        result[model] = _count(field, count)
    return result


def _layer(execution: Mapping[str, Any], field: str = _OVERRIDES) -> dict[str, int]:
    """Validate scalar settings and return a canonical per-model mapping for one control."""
    for key in _HELP:
        if key in execution:
            _count(key, execution[key])
    mapping = execution.get(field, {})
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return _overrides(mapping.items(), field)


def apply_overrides(execution: dict, args: argparse.Namespace) -> None:
    """Validate each layer independently before merging canonical model keys."""
    if _ADAPTIVE in execution and type(execution[_ADAPTIVE]) is not bool:
        raise ValueError("adaptive_trials must be a boolean")
    adaptive = getattr(args, _ADAPTIVE, None)
    if adaptive is not None:
        execution[_ADAPTIVE] = adaptive
    for field in MAP_FIELDS:
        file_values = _layer(execution, field)
        cli_values = getattr(args, field, None)
        if cli_values or field in execution:
            execution[field] = file_values | _overrides(cli_values or (), field)
    for key in _HELP:
        value = getattr(args, key, None)
        if value is not None:
            execution[key] = _count(key, value)


def controls(config: dict, enabled_names: Iterable[str]) -> dict[str, Any] | None:
    """Resolve defaults only after merging. No controls selects the original search."""
    execution = config.get("hyperparameters_optimization", {}).get("execution", {})
    if not isinstance(execution, dict):
        raise ValueError("hyperparameters_optimization.execution must be a mapping")
    adaptive = execution.get(_ADAPTIVE, False)
    if type(adaptive) is not bool:
        raise ValueError("adaptive_trials must be a boolean")
    if not adaptive and (FIELDS - {_ADAPTIVE}).isdisjoint(execution):
        return None
    overrides = _layer(execution)
    trials = _layer(execution, _TRIALS)
    disabled = (overrides.keys() | trials.keys()) - set(enabled_names)
    if disabled:
        raise ValueError(f"Scheduling requests for disabled classifiers: {sorted(disabled)}")
    if adaptive and not any(value > 1 for value in trials.values()):
        raise ValueError("adaptive_trials requires a trial_workers_by_model limit above one")
    workers = execution.get(_WORKERS, 1)
    threads = execution.get(_THREADS, None if workers == 1 else -1)
    budget = execution.get(_CPU)
    if budget is not None and budget > 0:
        if any(value > budget for value in (threads or -1, *overrides.values())):
            raise ValueError(f"Fixed classifier thread request exceeds {_CPU}={budget}")
    return {
        _WORKERS: workers,
        _CPU: budget,
        _THREADS: threads,
        _OVERRIDES: overrides,
        **({_TRIALS: trials} if trials else {}),
        **({_ADAPTIVE: True} if adaptive else {}),
        _MEMORY: execution.get(_MEMORY),
    }
