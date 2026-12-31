"""Compose offline operation pages from reviewed, public development data."""

import argparse
from dataclasses import dataclass
from enum import Enum

from Scripts.help_arguments import Note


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
