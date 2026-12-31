"""Verify offline argparse documentation against independent entry-specific reviews."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any

from Scripts.help_arguments import render_arguments
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot


@dataclass(frozen=True)
class Coverage:
    """Report raw counts per launcher, crediting only a complete verified argument section.

    Count each positional and option once. Count each distinct subcommand
    once under its canonical parent. Include command and flag aliases in
    spellings without multiplying child options by ancestor aliases.
    """

    entry: str
    actions: int
    spellings: int
    problem: str = ""

    def report(self) -> str:
        """Return deterministic counts and any blocker for the caller to redirect."""
        actions = 0 if self.problem else self.actions
        names = 0 if self.problem else self.spellings
        result = f"{self.entry} actions={actions}/{self.actions} spellings={names}/{self.spellings}"
        return result + (f" blocked={self.problem}" if self.problem else "")


def _counts(parser: dict[str, Any]) -> tuple[int, int]:
    """Count fresh declarations, rejecting unrendered actions and empty selectors."""
    actions = parser["actions"]
    members = sorted(index for group in parser["groups"] for index in group["members"])
    if members != list(range(len(actions))):
        raise ValueError("incomplete or duplicate action group membership")
    flags = [flag for action in actions for flag in action.get("flags", ())]
    if len(flags) != len(set(flags)):
        raise ValueError("duplicate option spelling")
    total = names = 0
    for action in actions:
        if "commands" not in action:
            total += 1
            names += len(action["flags"]) or 1
            continue
        if not action["commands"]:
            raise ValueError("empty command selector")
        for command in action["commands"]:
            if not any(
                text and text != argparse.SUPPRESS and text.strip()
                for text in (command["summary"], command["parser"]["description"])
            ):
                raise ValueError("missing command description")
            child_total, child_names = _counts(command["parser"])
            total += 1 + child_total
            names += len(command["names"]) + child_names
    return total, names


def review_digest(entry: str, metadata: str, section: str) -> str:
    """Pin the reviewed canonical snapshot and exact rendered argument section.

    Compute after checking semantics against the implementation. Store
    independently of generation. Never refresh during verification. A
    matching digest establishes freshness only.
    """
    data = json.dumps([entry, metadata, section], separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def verify_actions(entry: str, arguments: Arguments, section: str, approved: str) -> Coverage:
    """Compare an isolated parser with registered notes, published text and a prior review.

    Supply a fresh trusted parser and public defaults. No arguments are
    parsed. Unsupported inventories raise ValueError. Missing or stale
    evidence blocks the entire entry. Callers must fail on any problem
    and check the entry inventory separately before aggregating results.
    """
    if type(entry) is not str or not entry.strip() or not entry.isprintable():
        raise ValueError("invalid entry name")
    metadata = snapshot(arguments.parser)
    total, names = _counts(json.loads(metadata)["parser"])
    if not total:
        raise ValueError("empty action inventory")
    try:
        expected = render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
    except ValueError as error:
        return Coverage(entry, total, names, str(error) or "invalid declarations")
    if section != expected:
        return Coverage(entry, total, names, "argument section differs")
    if approved != review_digest(entry, metadata, expected):
        return Coverage(entry, total, names, "missing or stale review")
    return Coverage(entry, total, names)
