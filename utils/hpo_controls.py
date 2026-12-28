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
_MEMORY = "classifier_memory_budget_mb"
_HELP = {
    _WORKERS: "Maximum simultaneous classifiers (default 1, -1 automatic)",
    _CPU: "Total logical CPU slots (-1 all usable, -2 leave one free when possible)",
    _THREADS: "Slots per classifier (-1 shared dynamically, the default with concurrency)",
    _MEMORY: "Estimated total memory ceiling in MiB (positive integer)",
}
FIELDS = frozenset(_HELP) | {_OVERRIDES}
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
    minimum = -2 if key == _CPU else 1 if key == _MEMORY else -1
    if type(value) is not int or value == 0 or value < minimum:
        raise ValueError(f"Invalid {key} value {value!r}. {_HELP.get(key, _HELP[_THREADS])}")
    return value


def _parse_count(key: str, raw: str) -> int:
    if not re.fullmatch(r"-?[0-9]+", raw):
        raise ValueError(f"{key} requires an integer")
    return _count(key, int(raw))


def _parse_override(raw: str) -> tuple[str, int]:
    name, _, count = raw.partition("=")
    if not name.strip():
        raise ValueError("Expected MODEL=COUNT")
    return name.strip(), _parse_count(_OVERRIDES, count.strip())


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Keep CLI absence distinct from every explicit setting."""
    group = parser.add_argument_group("HPO classifier scheduling")
    for key, help_text in _HELP.items():
        group.add_argument("--" + key.replace("_", "-"), type=partial(_parse_count, key), help=help_text)
    group.add_argument(
        "--classifier-threads-by-model",
        type=_parse_override,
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


def _overrides(entries: Iterable[tuple[str, int]]) -> dict[str, int]:
    result = {}
    for key, count in entries:
        model = _canonical(key)
        if model in result:
            raise ValueError(f"Duplicate {_OVERRIDES} entry for {model}")
        result[model] = _count(_OVERRIDES, count)
    return result


def _layer(execution: Mapping[str, Any]) -> dict[str, int]:
    for key in _HELP:
        if key in execution:
            _count(key, execution[key])
    mapping = execution.get(_OVERRIDES, {})
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{_OVERRIDES} must be a mapping")
    return _overrides(mapping.items())


def apply_overrides(execution: dict, args: argparse.Namespace) -> None:
    """Validate each layer independently before merging canonical model keys."""
    file_values = _layer(execution)
    cli_values = getattr(args, _OVERRIDES, None)
    if cli_values or _OVERRIDES in execution:
        execution[_OVERRIDES] = file_values | _overrides(cli_values or ())
    for key in _HELP:
        value = getattr(args, key, None)
        if value is not None:
            execution[key] = _count(key, value)


def controls(config: dict, enabled_names: Iterable[str]) -> dict[str, Any] | None:
    """Resolve defaults only after merging. No controls selects the original search."""
    execution = config.get("hyperparameters_optimization", {}).get("execution", {})
    if not isinstance(execution, dict):
        raise ValueError("hyperparameters_optimization.execution must be a mapping")
    if FIELDS.isdisjoint(execution):
        return None
    overrides = _layer(execution)
    disabled = overrides.keys() - set(enabled_names)
    if disabled:
        raise ValueError(f"Thread requests for disabled classifiers: {sorted(disabled)}")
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
        _MEMORY: execution.get(_MEMORY),
    }
