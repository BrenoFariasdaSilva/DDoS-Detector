"""Check parser documentation denominators and reject stale evidence without executing a CLI."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from Scripts.cli_action_coverage import Coverage, review_digest, verify_actions
from Scripts.help_arguments import Note, render_arguments
from Scripts.help_documentation import documentation_check
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot


def test_published_section() -> None:
    """Compare the actual Make pilot with a separately pinned nine-action review."""
    arguments = documentation_check().arguments
    assert isinstance(arguments, Arguments)
    makefile = (Path(__file__).parents[1] / "Makefile").read_text(encoding="utf-8")
    page = makefile.split("override define HELP_PAGE_check-docstrings\n", 1)[1]
    section = page.split("\nArguments\n", 1)[1].split("\nExample:", 1)[0]
    approved = "34b16022365d7f7fc2a14b2195422269316923de8c9b6b554a9e0c7fb05bd3c7"
    with patch.object(argparse.ArgumentParser, "parse_known_args", side_effect=AssertionError):
        result = verify_actions("check-docstrings", arguments, section, approved)
    assert result == Coverage("check-docstrings", 9, 11)


def _arguments() -> Arguments:
    """Exercise nested aliases, positional arguments and a required conflict group."""
    cli = argparse.ArgumentParser(prog="tool", add_help=False)
    mode = cli.add_subparsers().add_parser("mode", aliases=["m"], help="Select mode", add_help=False)
    run = mode.add_subparsers().add_parser("run", aliases=["go"], help="Run checks", add_help=False)
    run.add_argument("file", help="Input path")
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("-n", "--number", type=int, nargs="?", const=0, choices=[0, 1], help="Limit")
    group.add_argument("--all", action="store_true", help="Use all records")
    notes = (
        Note(("mode", "run", "file"), "Path", "Required", "Once", "None", "CLI only"),
        Note(("mode", "run", "-n"), "Integer", "None", "Last wins", "None", "CLI only"),
        Note(("mode", "run", "--all"), "Switch", "False", "Enable", "None", "CLI only"),
    )
    return Arguments(cli, snapshot(cli), notes)


def test_nested_counts(capsys: pytest.CaptureFixture[str]) -> None:
    """Count aliases without multiplying the shared subtree or writing output."""
    args = _arguments()
    section = render_arguments(args.parser, args.snapshot, args.notes)
    approved = review_digest("tool", args.snapshot, section)
    assert "Constant: 0" in section and "Parser default: false" in section
    assert verify_actions("tool", _arguments(), section, approved).report() == "tool actions=5/5 spellings=8/8"
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("removed", ["--number", "aliases: m", "aliases: go", "Exactly one", "Usage: Once"])
def test_missing_text(removed: str) -> None:
    """Withhold all credit when a published section drops even one alias or constraint."""
    args = _arguments()
    section = render_arguments(args.parser, args.snapshot, args.notes)
    approved = review_digest("tool", args.snapshot, section)
    result = verify_actions("tool", args, section.replace(removed, ""), approved)
    assert result.report() == "tool actions=0/5 spellings=0/8 blocked=argument section differs"


def test_removed_action() -> None:
    """Derive the denominator from the new parser even when evidence is stale."""
    args = _arguments()
    cli = argparse.ArgumentParser(prog="tool", add_help=False)
    cli.add_argument("file")
    result = verify_actions("tool", replace(args, parser=cli), "", "")
    assert result.problem and (result.actions, result.spellings) == (1, 1)


@pytest.mark.parametrize("field", ["values", "default", "usage", "yaml", "precedence"])
def test_unreviewed_notes(field: str) -> None:
    """Reject partial notes and regenerated pages with unreviewed operational advice."""
    args = _arguments()
    section = render_arguments(args.parser, args.snapshot, args.notes)
    approved = review_digest("tool", args.snapshot, section)
    partial = replace(args, notes=args.notes[:-1])
    assert verify_actions("tool", partial, section, approved).problem
    changed = Note(**{**vars(args.notes[-1]), field: "Changed"})
    updated = replace(args, notes=(*partial.notes, changed))
    new = render_arguments(updated.parser, updated.snapshot, updated.notes)
    assert verify_actions("tool", updated, new, approved).problem == "missing or stale review"


def test_default_drift() -> None:
    """Keep zero distinct from false even if fresh text and metadata agree."""
    args = _arguments()
    section = render_arguments(args.parser, args.snapshot, args.notes)
    approved = review_digest("tool", args.snapshot, section)
    assert verify_actions("other", args, section, approved).problem
    assert verify_actions("tool", args, section, "").problem
    args.parser.set_defaults(enabled=False)
    before = snapshot(args.parser)
    args.parser.set_defaults(enabled=0)
    after = snapshot(args.parser)
    assert before != after
    previous = review_digest("tool", before, section)
    assert verify_actions("tool", replace(args, snapshot=after), section, previous).problem


def test_empty_inventory() -> None:
    """Fail explicitly without counting absent or unrenderable declarations."""
    cli = argparse.ArgumentParser(prog="tool", add_help=False)
    args = Arguments(cli, snapshot(cli), ())
    with pytest.raises(ValueError, match="empty action"):
        verify_actions("tool", args, "", "")
    commands = cli.add_subparsers()
    with pytest.raises(ValueError, match="empty command"):
        verify_actions("tool", args, "", "")
    commands.add_parser("run")
    with pytest.raises(ValueError, match="missing command description"):
        verify_actions("tool", args, "", "")


def test_duplicate_spelling() -> None:
    """Reject repeated flags even when argparse accepts them on the same action."""
    cli = argparse.ArgumentParser(prog="tool", add_help=False)
    cli.add_argument("--x", "--x", help="Example")
    with pytest.raises(ValueError, match="duplicate option spelling"):
        verify_actions("tool", Arguments(cli, snapshot(cli), ()), "", "")


def test_sibling_flags() -> None:
    """Keep repeated flags on independent command paths in separate denominators."""
    cli = argparse.ArgumentParser(prog="tool", add_help=False)
    commands = cli.add_subparsers()
    notes = []
    for name in ("read", "write"):
        command = commands.add_parser(name, help=name, add_help=False)
        command.add_argument("--file", help="Path")
        notes.append(Note((name, "--file"), "Path", "None", "Last wins", "None", "CLI only"))
    args = Arguments(cli, snapshot(cli), tuple(notes))
    section = render_arguments(cli, args.snapshot, args.notes)
    approved = review_digest("tool", args.snapshot, section)
    assert verify_actions("tool", args, section, approved) == Coverage("tool", 4, 4)
