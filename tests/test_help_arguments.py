"""Require argument pages to track actual declarations and reviewed behavior."""

import argparse

import pytest

from Scripts.help_arguments import Note, _argument, render_arguments
from Scripts.parser_metadata import snapshot


def _note(*key: str, description: str = "") -> Note:
    """Describe a fixture count with an explicit zero override."""
    return Note(key, "integer, 0 to 2", "0", "last value wins", "demo.count", "CLI over YAML", description)


def test_native_invocation_and_zero_values() -> None:
    """Keep both names, explicit zero and every choice including the no-value constant."""
    cli = argparse.ArgumentParser(prog="fixture")
    action = cli.add_argument(
        "-n", "--count", choices=[0, 1, 2], nargs="?", type=int, const=1, default=0, help="Count (default %(default)s)"
    )
    lines = _argument(cli._get_formatter(), action, _note("-n"))
    assert lines[0].startswith("-n") and "--count" in lines[0] and "Count (default 0)" in lines[0]
    assert "  Parser default: 0" in lines
    assert "  Choices: 0, 1, 2" in lines
    assert "  Constant: 1" in lines


def test_description_ownership() -> None:
    """Require a fallback for hidden help but reject replacements for native prose."""
    cli = argparse.ArgumentParser(prog="fixture")
    action = cli.add_argument("items", help=argparse.SUPPRESS)
    with pytest.raises(ValueError, match="missing"):
        _argument(cli._get_formatter(), action, _note("items"))
    action.help = "Item count"
    with pytest.raises(ValueError, match="duplicate"):
        _argument(cli._get_formatter(), action, _note("items", description="Other count"))


def test_nested_conflicts_and_aliases() -> None:
    """Follow canonical command paths while displaying aliases and required conflicts."""
    cli = argparse.ArgumentParser(prog="fixture", add_help=False)
    commands = cli.add_subparsers(required=True)
    run = commands.add_parser("run", aliases=["go"], help="Run groups", add_help=False)
    flags = run.add_mutually_exclusive_group(required=True)
    flags.add_argument("--fast", action="store_true", help="Fast path")
    flags.add_argument("--slow", action="store_true", help="Slow path")
    run.add_argument("items", nargs="+", help="Counts")
    notes = [Note(("run", name), "switch", "false", "once", "none", "CLI only") for name in ("--fast", "--slow")]
    notes.append(_note("run", "items"))
    text = render_arguments(cli, snapshot(cli), notes)
    assert "Required command\nCommand run (aliases: go)  Run groups" in text
    assert "Exactly one of --fast, --slow" in text
    assert "items  Counts" in text and "Parser default: false" in text


def test_complete_unique_notes() -> None:
    """Reject stale, missing, extraneous and repeated records before returning a page."""
    cli = argparse.ArgumentParser(prog="fixture", add_help=False)
    cli.add_argument("--count", help="Count")
    expected = snapshot(cli)
    count = _note("--count")
    for notes in ([], [count, count], [count, _note("--removed")]):
        with pytest.raises(ValueError, match="argument note"):
            render_arguments(cli, expected, notes)
    cli.set_defaults(count=9)
    with pytest.raises(ValueError, match="metadata differs"):
        render_arguments(cli, expected, [count])


def test_documentation_parser_keeps_native_syntax() -> None:
    """Match real option syntax and report effective behavior without evaluating a config."""
    from Scripts.documentation_report import parser

    cli = parser(check=True)
    notes = []
    for action in cli._actions:
        name = action.option_strings[0]
        notes.append(Note((name,), "fixture type", "fixture default", "fixture order", "fixture key", "CLI over YAML"))
    before = cli.format_help()
    text = render_arguments(cli, snapshot(cli), notes)
    formatter = cli._get_formatter()
    for action in cli._actions:
        assert f"{formatter._format_action_invocation(action)}  {action.help}" in text.splitlines()
    assert "--details, --no-details" in text and "enable or disable" in text
    assert "show help and exit" in text and "CLI over YAML" in text
    assert argparse.SUPPRESS not in text
    assert cli.format_help() == before


@pytest.mark.parametrize("value", ["", "   ", "\x1b[31mhidden"])
def test_invalid_operational_details(value: str) -> None:
    """Refuse blank or terminal-dependent supplemental content."""
    cli = argparse.ArgumentParser(prog="fixture", add_help=False)
    cli.add_argument("--count", help="Count")
    note = Note(("--count",), value, "0", "once", "none", "CLI only")
    with pytest.raises(ValueError, match="argument detail"):
        render_arguments(cli, snapshot(cli), [note])


def test_empty_parser_is_not_an_optionless_declaration() -> None:
    """Require the target owner to classify an operation without exposed arguments."""
    cli = argparse.ArgumentParser(prog="empty", add_help=False)
    with pytest.raises(ValueError, match="empty"):
        render_arguments(cli, snapshot(cli), [])


def test_bound_types_and_significant_spaces() -> None:
    """Show the effective converter and preserve whitespace in example values and defaults."""
    cli = argparse.ArgumentParser(prog="fixture", add_help=False)
    cli.add_argument("--count", type=int, help="Count")
    cli.register("type", int, float)
    cli.add_argument("--label", default="group  one", help="Label")
    label = Note(("--label",), "text", '"group  one"', 'quote "group  one"', "none", "CLI only")
    count = Note(("--count",), "number", "unset", "once", "none", "CLI only")
    text = render_arguments(cli, snapshot(cli), [count, label])
    assert "Converter: builtins.float" in text
    assert 'quote "group  one"' in text
    assert 'Parser default: "group  one"' in text


def test_parent_options_precede_child_scope() -> None:
    """Show top-level flags before commands and hide suppressed summary markers."""
    cli = argparse.ArgumentParser(prog="fixture", add_help=False)
    commands = cli.add_subparsers(help="Select an action")
    cli.add_argument("--root", help="Global count")
    run = commands.add_parser("run", help=argparse.SUPPRESS, add_help=False)
    run.add_argument("--local", help="Local count")
    notes = [_note("--root"), _note("run", "--local")]
    text = render_arguments(cli, snapshot(cli), notes)
    assert "Select an action" in text and argparse.SUPPRESS not in text
    assert "top level / options" in text and "run / options" in text
    assert text.index("--root") < text.index("Command run") < text.index("--local")


def test_command_templates_and_empty_selector() -> None:
    """Expand parent help and child descriptions with the proper command name."""
    cli = argparse.ArgumentParser(prog="fixture", add_help=False)
    commands = cli.add_subparsers(required=True, title="Commands", description="Choose for %(prog)s")
    with pytest.raises(ValueError, match="empty command selector"):
        render_arguments(cli, snapshot(cli), [])
    commands.add_parser("run", help="Run %(prog)s", add_help=False)
    child = commands.add_parser("read", description="Read with %(prog)s", add_help=False)
    text = render_arguments(cli, snapshot(cli), [])
    for expected in ("Choose for fixture", "Run fixture"):
        assert expected in cli.format_help() and expected in text
    assert "Read with fixture read" in child.format_help() and "Read with fixture read" in text
