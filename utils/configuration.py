"""Shared YAML IO and recursive configuration primitives.

Callers own default discovery, fallback policies, and exception reporting.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


def read_yaml(
    path: str | Path, loader: Callable[..., Any], *, encoding: str | None = "utf-8", empty_mapping: bool = True
) -> Any:
    """Read YAML with the caller's loader and historical empty-value policy."""
    with open(path, "r", encoding=encoding) as stream:
        return parse_yaml(stream, loader, empty_mapping=empty_mapping)


def parse_yaml(stream: Any, loader: Callable[..., Any], *, empty_mapping: bool = True) -> Any:
    """Parse an already-open YAML stream, preserving falsey-value handling."""
    value = loader(stream)
    # Producers such as Extra Trees and the descriptor hash the entire mapping.
    # Operational settings are read separately, outside scientific identities.
    operational = {
        "provenance",
        "demo_setup",
        "demo",
        "demo_analysis",
        "demo_recovery",
        "demo_container",
        "benchmark",
        "reproduction",
    }
    if isinstance(value, dict) and value.keys() & operational:
        value = {key: item for key, item in value.items() if key not in operational}
    return (value or {}) if empty_mapping else value


def require_mapping(value: Any, message: str) -> dict:
    """Return a mapping unchanged, or raise the caller's validation error."""
    if not isinstance(value, dict):
        raise ValueError(message)
    return value


def merge_dicts(
    base: dict,
    override: dict,
    recurse: Callable[..., dict],
    *,
    copy_method: bool = False,
    allow_empty_override: bool = False,
) -> dict:
    """Shallow-copy the base; recurse only when both values are dictionaries.

    The recursion callback retains entry-point exception reporting and legacy
    handling of falsey overrides. Untouched values retain their identity.
    """
    result = base.copy() if copy_method else dict(base)
    items = (override or {}) if allow_empty_override else override
    for key, value in items.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = recurse(result[key], value)
        else:
            result[key] = value
    return result


def validate_worker_count(value: Any, message: str, *, allow_negative: bool = False) -> int:
    """Validate strict integer worker counts under the caller's negative-value policy."""
    if isinstance(value, bool) or not isinstance(value, int) or value == 0:
        raise ValueError(message)
    if not allow_negative and value < -1:
        raise ValueError(message)
    return value
