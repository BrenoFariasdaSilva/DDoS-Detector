"""Compose offline operation pages from reviewed, public development data."""

import argparse
from dataclasses import dataclass
from enum import Enum
import re

from Scripts.help_arguments import Note, render_arguments


@dataclass(frozen=True)
class Arguments:
    """Bind a trusted development parser to its reviewed snapshot and usage notes."""

    parser: argparse.ArgumentParser
    snapshot: str
    notes: tuple[Note, ...]


class NoArguments(Enum):
    """Mark an explicit review decision that the operation accepts no script arguments."""

    VERIFIED = "No script arguments are accepted."


@dataclass(frozen=True)
class Operation:
    """Describe one target without reading the machine or executing recipes.

    Give each supported platform's actual launcher, flags and prerequisites.
    Use None only for an unsupported platform or absent logging. Explain
    presets, toggles, aliases, unsupported inputs and configuration overrides
    in the relevant sections. Use public examples without live settings.
    """

    target: str
    purpose: str
    unix: str | None
    windows: str | None
    prerequisites: str
    presets: str
    make: str
    environment: str
    yaml: str
    precedence: str
    inputs: str
    outputs: str
    effects: str
    errors: str
    quoting: str
    examples: tuple[str, ...]
    arguments: Arguments | NoArguments
    logs: str | None = None


def _detail(label: str, value: str) -> str:
    """Require one printable line of prose, preserving significant interior spaces."""
    if type(value) is not str or not value.strip() or not value.isprintable():
        raise ValueError(f"invalid {label}")
    return f"{label}: {value}"


def _platforms(operation: Operation) -> list[str]:
    """Always describe both platforms without consulting the host OS."""
    if operation.unix is None and operation.windows is None:
        raise ValueError("no supported platform")
    return [
        _detail("Unix", "Unsupported" if operation.unix is None else operation.unix),
        _detail("Windows", "Unsupported" if operation.windows is None else operation.windows),
    ]


def _examples(invocation: str, examples: tuple[str, ...]) -> list[str]:
    """Require complete examples beginning with the exact advertised invocation."""
    if type(examples) is not tuple or not examples:
        raise ValueError("missing examples")
    lines = []
    for example in examples:
        line = _detail("Example", example)
        if example != invocation and not example.startswith(invocation + " "):
            raise ValueError("wrong example target")
        lines.append(line)
    return lines


def render_page(target: str, operation: Operation) -> str:
    """Return one deterministic plain page without a trailing newline.

    Supply the target independently from the Make inventory. Reject mismatched
    names, blank sections and missing argument decisions with ValueError.
    The caller owns semantic review and literal encoding for Make.
    """
    if (
        type(target) is not str
        or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", target)
        or operation.target != target
    ):
        raise ValueError("invalid operation target")
    invocation = f"make {target}"
    lines = [
        _detail("Target", target),
        _detail("Purpose", operation.purpose),
        _detail("Invocation", invocation),
        *_platforms(operation),
        _detail("Prerequisites", operation.prerequisites),
        _detail("Presets", operation.presets),
        _detail("Make variables", operation.make),
        _detail("Environment", operation.environment),
        _detail("YAML", operation.yaml),
        _detail("Precedence", operation.precedence),
        _detail("Inputs", operation.inputs),
        _detail("Outputs", operation.outputs),
        _detail("Side effects", operation.effects),
    ]
    if operation.logs is not None:
        lines.append(_detail("Logs", operation.logs))
    lines.extend([_detail("Common errors", operation.errors), _detail("Quoting", operation.quoting), "Arguments"])
    arguments = operation.arguments
    if arguments is NoArguments.VERIFIED:
        lines.append(arguments.value)
    elif isinstance(arguments, Arguments):
        lines.append(render_arguments(arguments.parser, arguments.snapshot, arguments.notes))
    else:
        raise ValueError("missing argument decision")
    lines.extend(_examples(invocation, operation.examples))
    return "\n".join(lines)
