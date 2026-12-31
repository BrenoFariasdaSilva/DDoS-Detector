"""Require argument pages to track actual declarations and reviewed behavior."""

import argparse

import pytest

from Scripts.help_arguments import Note, _argument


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
