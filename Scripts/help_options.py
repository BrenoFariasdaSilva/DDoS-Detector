"""Describe the help coverage command independently of its verification engine."""

import argparse

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot

ENTRY = "python -B -m Scripts.check_help"


def options() -> Arguments:
    """Declare development switches with their public defaults, independent of local history."""
    cli = argparse.ArgumentParser(prog=ENTRY, allow_abbrev=False, add_help=False)
    cli.add_argument("-h", "--help", action="store_true", help="Show this page without probing or reading history.")
    cli.add_argument("--base", metavar="SHA", help="Compare against the unique merge base with this local commit.")
    cli.add_argument("--final", action="store_true", help="Require complete route and argument evidence.")
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Help takes priority over checks."),
        Note(
            ("--base",), "40 hexadecimal digits", "Local origin/main", "Last value wins.", "None", "CLI then default."
        ),
        Note(("--final",), "Switch", "Off, rollout checks only", "Repeatable.", "None", "CLI then default."),
    )
    return Arguments(cli, snapshot(cli), notes)


def section(arguments: Arguments) -> str:
    """Use the same argument section for standalone help and independent verification."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
