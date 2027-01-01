"""Capture argparse declarations from trusted, offline parser factories.

Callers supply a fully constructed parser with stable, public fixture values.
Never construct operational parsers or include live settings in published data.
"""

import argparse
from dataclasses import dataclass
from functools import partial
import json
import math
import sys
from types import FunctionType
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


def _text(value: object) -> str | None:
    """Reject non-text metadata without copying it or invoking a formatter."""
    if value is None or type(value) is str:
        return value
    raise ValueError("expected plain parser text")


def _symbol(value: object) -> str:
    """Identify a named converter or action by its binding without calling it."""
    if isinstance(value, partial):
        return _bound_converter(value)
    module = getattr(value, "__module__", None)
    name = getattr(value, "__qualname__", None)
    if not module or not name or "<lambda>" in name:
        raise ValueError("a stable named parser binding is required")
    symbol = f"{module}.{name}"
    if symbol.startswith("partial("):
        raise ValueError("reserved parser binding")
    return symbol


def _bound_converter(value: partial) -> str:
    """Record one scheduling field bound to a named module function without running the converter."""
    if type(value) is not partial or value.keywords or len(value.args) != 1:
        raise ValueError("expected a single bound parser key")
    key = value.args[0]
    if type(key) is not str or not key.isascii() or not key.isidentifier():
        raise ValueError("expected a plain parser field name")
    function = value.func
    if type(function) is not FunctionType or function.__closure__ or not function.__qualname__.isidentifier():
        raise ValueError("expected a module-level parser converter")
    module = function.__module__
    if type(module) is not str or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("invalid converter module")
    owner = sys.modules.get(module)
    if owner is None or vars(owner).get(function.__qualname__) is not function:
        raise ValueError("unresolved parser converter")
    return f"partial({_symbol(function)}, {key!r})"


@dataclass(frozen=True)
class Option:
    """One positional or named argument, retaining native help templates and suppression.

    Empty flags indicate a positional. The converter names the declared
    callable. A snapshot also resolves the parser's effective converter.
    Arity, default, constant and choices retain argparse values.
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
    version: str | None


def option(action: argparse.Action) -> Option:
    """Copy a single action without consuming generators or evaluating validators.

    Raise ValueError for command selectors, unordered or lazy choices, anonymous
    or registered converters and unsupported values. Keep declaration order.
    """
    if isinstance(action, argparse._SubParsersAction):
        raise ValueError("subcommands require a command snapshot")
    choices = action.choices
    if choices is not None and type(choices) not in (tuple, list, range, str, dict):
        raise ValueError("expected ordered reusable choices")
    converter = action.type
    if isinstance(converter, str):
        raise ValueError("registered converter requires an explicit named callable")
    return Option(
        tuple(action.option_strings),
        action.dest,
        _symbol(type(action)),
        None if converter is None else _symbol(converter),
        action.nargs,
        action.required,
        _value(action.default),
        _value(action.const),
        None if choices is None else [_scalar(item) for item in choices],
        _value(action.metavar),
        _text(action.help),
        _text(getattr(action, "version", None)),
    )


def _commands(selector: argparse._SubParsersAction, parents: frozenset[int]) -> dict[str, object]:
    """Group aliases by parser identity and keep subcommand summaries in declaration order."""
    summaries = {item.dest: _text(item.help) for item in selector._choices_actions}
    children: dict[int, tuple[argparse.ArgumentParser, list[str]]] = {}
    for name, child in selector.choices.items():
        children.setdefault(id(child), (child, []))[1].append(name)
    return {
        "dest": selector.dest,
        "required": selector.required,
        "metavar": selector.metavar,
        "help": _text(selector.help),
        "default": _value(selector.default),
        "commands": [
            {"names": names, "summary": summaries.get(names[0]), "parser": _parser(child, parents)}
            for child, names in children.values()
        ],
    }


def _parser(parser: argparse.ArgumentParser, parents: frozenset[int]) -> dict[str, object]:
    """Capture one parser, rejecting cycles and preserving action indices for group membership."""
    if id(parser) in parents:
        raise ValueError("cyclic subcommand parser")
    indices = {id(action): index for index, action in enumerate(parser._actions)}
    return {
        "prog": _text(parser.prog),
        "description": _text(parser.description),
        "epilog": _text(parser.epilog),
        "usage": _text(parser.usage),
        "prefix_chars": _text(parser.prefix_chars),
        "allow_abbrev": parser.allow_abbrev,
        "defaults": {name: _value(value) for name, value in parser._defaults.items()},
        "actions": [
            (
                _commands(action, parents | {id(parser)})
                if isinstance(action, argparse._SubParsersAction)
                else {
                    **vars(option(action)),
                    "effective_converter": _symbol(parser._registry_get("type", action.type, action.type)),
                }
            )
            for action in parser._actions
        ],
        "groups": [
            {
                "title": _text(group.title),
                "description": _text(group.description),
                "members": [indices[id(item)] for item in group._group_actions],
            }
            for group in parser._action_groups
        ],
        "conflicts": [
            {"required": group.required, "members": [indices[id(item)] for item in group._group_actions]}
            for group in parser._mutually_exclusive_groups
        ],
    }


def snapshot(parser: argparse.ArgumentParser) -> str:
    """Return canonical JSON from an offline parser without formatting or parsing arguments.

    Supply a stable program name, locale and computed defaults. The caller
    controls parser construction and must exclude secrets and live settings.
    Unsupported values or cyclic subcommands raise ValueError.
    """
    record = {"schema": 1, "parser": _parser(parser, frozenset())}
    try:
        return json.dumps(record, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    except TypeError as error:
        raise ValueError("unsupported parser metadata") from error


def verify_snapshot(parser: argparse.ArgumentParser, expected: str) -> None:
    """Reject incomplete, outdated or noncanonical metadata against an independent fresh parser."""
    if snapshot(parser) != expected:
        raise ValueError("parser metadata differs from the reviewed snapshot")
