"""Capture argparse declarations from trusted, offline parser factories.

Callers supply a fully constructed parser with stable, public fixture values.
Never construct operational parsers or include live settings in published data.
"""

import argparse
from dataclasses import dataclass
import math
from typing import TypeAlias, cast

Scalar: TypeAlias = str | int | float | bool | None
Value: TypeAlias = Scalar | list[Scalar] | dict[str, list[Scalar]]


def _scalar(value: object) -> Scalar:
    """Accept only finite JSON primitives without invoking arbitrary string conversions."""
    if value is None or type(value) in (str, int, bool):
        return cast(Scalar, value)
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("expected a finite scalar in parser metadata")


def _value(value: object) -> Value:
    """Preserve list and tuple defaults distinctly and reject opaque runtime objects."""
    if type(value) is tuple:
        return {"tuple": [_scalar(item) for item in value]}
    if type(value) is list:
        return [_scalar(item) for item in value]
    return _scalar(value)


def _symbol(value: object) -> str:
    """Identify a named converter or action by its binding without calling it."""
    module = getattr(value, "__module__", None)
    name = getattr(value, "__qualname__", None)
    if not module or not name or "<lambda>" in name:
        raise ValueError("a stable named parser binding is required")
    return f"{module}.{name}"


@dataclass(frozen=True)
class Option:
    """One positional or named argument, retaining native help templates and suppression.

    Empty flags indicate a positional. The converter is a qualified name or
    registry key. Arity, default, constant and choices retain argparse values.
    """

    flags: tuple[str, ...]
    dest: str
    action: str
    converter: str | None
    nargs: str | int | None
    required: bool
    default: Value
    const: Value
    choices: list[Scalar] | None
    metavar: Value
    help: str | None


def option(action: argparse.Action) -> Option:
    """Copy a single action without consuming generators or evaluating validators.

    Raise ValueError for command selectors, unordered or lazy choices, anonymous
    converters and unsupported default values. Preserve registration order.
    """
    if isinstance(action, argparse._SubParsersAction):
        raise ValueError("subcommands require a command snapshot")
    choices = action.choices
    if choices is not None and type(choices) not in (tuple, list, range, str, dict):
        raise ValueError("expected ordered reusable choices")
    converter = action.type
    return Option(
        tuple(action.option_strings),
        action.dest,
        _symbol(type(action)),
        converter if converter is None or isinstance(converter, str) else _symbol(converter),
        action.nargs,
        action.required,
        _value(action.default),
        _value(action.const),
        None if choices is None else [_scalar(item) for item in choices],
        _value(action.metavar),
        action.help,
    )
