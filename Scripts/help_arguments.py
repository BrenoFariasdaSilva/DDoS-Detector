"""Render checked argparse declarations and reviewed operational notes during development."""

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
import json
from typing import Any

from Scripts.parser_metadata import verify_snapshot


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
    """Keep significant spaces in examples and reject missing text or terminal controls."""
    if type(text) is not str or not text.strip():
        raise ValueError("missing argument detail")
    line = text.replace("\n", " ").replace("\t", " ")
    if not line.isprintable():
        raise ValueError("nonprinting argument detail")
    return line


_ACTIONS = {
    "_StoreAction": "store value",
    "_StoreTrueAction": "enable",
    "_StoreFalseAction": "disable",
    "_StoreConstAction": "store constant",
    "_AppendAction": "append",
    "_AppendConstAction": "append constant",
    "_CountAction": "count occurrences",
    "_ExtendAction": "extend list",
    "_HelpAction": "show help and exit",
    "_VersionAction": "show version and exit",
    "BooleanOptionalAction": "enable or disable",
}
_ARITY = {"?": "zero or one", "+": "one or more", "*": "zero or more", "...": "remaining arguments"}


def _argument(formatter: argparse.HelpFormatter, action: argparse.Action, note: Note) -> list[str]:
    """Render an already verified action, keeping aliases and native help on the first line."""
    visible = bool(action.help and action.help != argparse.SUPPRESS)
    if visible and note.description:
        raise ValueError(f"duplicate description for {note.key}")
    description = formatter._expand_help(action) if visible else note.description
    invocation = formatter._format_action_invocation(action)
    required = "required" if action.required else "optional"
    arity = 1 if action.nargs is None else action.nargs
    kind = type(action).__name__
    behavior = _ACTIONS.get(kind, f"custom action {kind}")
    lines = [
        f"{_line(invocation)}  {_line(description)}",
        f"  {required.capitalize()} / {behavior} / values per occurrence {_ARITY.get(str(arity), str(arity))}",
        f"  Values: {_line(note.values)}",
        f"  Default: {_line(note.default)}",
        f"  Usage: {_line(note.usage)}",
        f"  YAML: {_line(note.yaml)}",
        f"  Precedence: {_line(note.precedence)}",
    ]
    if isinstance(action, argparse._VersionAction) and action.version:
        lines.append('  Version: ' + _line(action.version.replace('%(prog)s', formatter._prog)))
    if action.choices is not None:
        lines.append("  Choices: " + ", ".join(json.dumps(item, ensure_ascii=False) for item in action.choices))
    if action.default != argparse.SUPPRESS:
        lines.append("  Parser default: " + json.dumps(action.default, ensure_ascii=False))
    if action.const is not None:
        lines.append("  Constant: " + json.dumps(action.const, ensure_ascii=False))
    return lines


def _name(action: argparse.Action) -> str:
    """Use the canonical spelling for supplement lookup and conflict messages."""
    return action.option_strings[0] if action.option_strings else action.dest


def _description(text: str, prog: str) -> str:
    """Expand the program placeholder in descriptions using argparse conventions."""
    return text % {"prog": prog} if "%(prog)" in text else text


def _command(
    cli: argparse.ArgumentParser,
    record: dict[str, Any],
    path: tuple[str, ...],
    pending: dict[tuple[str, ...], Note],
) -> list[str]:
    """Walk one verified command in registration order and consume each matching note once."""
    formatter = argparse.HelpFormatter(cli.prog, width=100)
    scope = " ".join(path) if path else "top level"
    lines = []
    children = []
    for conflict in record["conflicts"]:
        names = [_name(cli._actions[i]) for i in conflict["members"]]
        rule = "Exactly one" if conflict["required"] else "At most one"
        lines.append(f"{scope} / {rule} of " + ", ".join(_line(name) for name in names))
    for group in record["groups"]:
        if not group["members"]:
            continue
        lines.append(f"{scope} / {_line(group['title'])}")
        if group["description"]:
            lines.append(_line(_description(group["description"], cli.prog)))
        for index in group["members"]:
            action = cli._actions[index]
            if isinstance(action, argparse._SubParsersAction):
                if not action.choices:
                    raise ValueError("empty command selector")
                summaries = {item.dest: item for item in action._choices_actions}
                lines.append("Required command" if action.required else "Optional command")
                if action.help and action.help != argparse.SUPPRESS:
                    lines.append(_line(formatter._expand_help(action)))
                for child in record["actions"][index]["commands"]:
                    names = child["names"]
                    primary = names[0]
                    summary = child["summary"]
                    if summary and summary != argparse.SUPPRESS:
                        summary = formatter._expand_help(summaries[primary])
                    else:
                        description = child["parser"]["description"]
                        summary = ""
                        if description and description != argparse.SUPPRESS:
                            summary = _description(description, action.choices[primary].prog)
                    label = " ".join((*path, primary))
                    aliases = f" (aliases: {', '.join(names[1:])})" if names[1:] else ""
                    children.append("Command " + _line(label + aliases) + ("  " + _line(summary) if summary else ""))
                    children.extend(_command(action.choices[primary], child["parser"], (*path, primary), pending))
                continue
            key = (*path, _name(action))
            note = pending.pop(key, None)
            if note is None:
                raise ValueError(f"missing argument note for {key}")
            lines.extend(_argument(formatter, action, note))
            converter = record["actions"][index]["effective_converter"]
            if action.nargs != 0 and converter != "argparse.ArgumentParser.__init__.<locals>.identity":
                lines.append("  Converter: " + _line(converter))
    return lines + children


def render_arguments(cli: argparse.ArgumentParser, expected: str, notes: Iterable[Note]) -> str:
    """Verify a trusted development parser and return plain lines without a trailing newline.

    Compare the current declarations with the reviewed canonical JSON before
    formatting. Use only stable public values. Each argument needs one note.
    Reject stale snapshots, ambiguous keys, incomplete notes and unused notes
    with ValueError. No CLI arguments are parsed or validators called.
    """
    verify_snapshot(cli, expected)
    pending = {}
    for note in notes:
        if note.key in pending:
            raise ValueError(f"duplicate argument note for {note.key}")
        pending[note.key] = note
    lines = _command(cli, json.loads(expected)["parser"], (), pending)
    if pending:
        raise ValueError(f"unused argument note for {next(iter(pending))}")
    if not lines:
        raise ValueError("empty argument page")
    return "\n".join(_line(line) for line in lines)
