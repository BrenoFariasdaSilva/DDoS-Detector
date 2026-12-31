"""Render checked argparse declarations and reviewed operational notes during development."""

import argparse
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Note:
    """Supply semantics absent from argparse for one action on a canonical command path.

    Use primary subcommand names followed by the first flag or positional
    destination. Explain type, units and limits in values, and repetition,
    ordering and application conflicts in usage. State when no YAML key
    applies. Describe the effective default separately from the parser value.
    Supply a description only for actions without visible native help.
    """

    key: tuple[str, ...]
    values: str
    default: str
    usage: str
    yaml: str
    precedence: str
    description: str = ""


def _line(text: str) -> str:
    """Collapse whitespace for plain output and reject missing text or control sequences."""
    if type(text) is not str or not text.strip():
        raise ValueError("missing argument detail")
    line = " ".join(text.split())
    if not line.isprintable():
        raise ValueError("nonprinting argument detail")
    return line


def _argument(formatter: argparse.HelpFormatter, action: argparse.Action, note: Note) -> list[str]:
    """Render an already verified action, keeping aliases and native help on the first line."""
    visible = bool(action.help and action.help != argparse.SUPPRESS)
    if visible and note.description:
        raise ValueError(f"duplicate description for {note.key}")
    description = formatter._expand_help(action) if visible else note.description
    invocation = formatter._format_action_invocation(action)
    required = "required" if action.required else "optional"
    arity = 1 if action.nargs is None else action.nargs
    lines = [
        f"{_line(invocation)}  {_line(description)}",
        f"  {required.capitalize()} / values per occurrence {arity} / {_line(note.values)}",
        f"  Default: {_line(note.default)}",
        f"  Usage: {_line(note.usage)}",
        f"  YAML: {_line(note.yaml)}",
        f"  Precedence: {_line(note.precedence)}",
    ]
    if action.choices is not None:
        lines.append("  Choices: " + ", ".join(json.dumps(item, ensure_ascii=False) for item in action.choices))
    if action.default != argparse.SUPPRESS:
        lines.append("  Parser default: " + json.dumps(action.default, ensure_ascii=False))
    if action.const is not None:
        lines.append("  Constant: " + json.dumps(action.const, ensure_ascii=False))
    return lines
