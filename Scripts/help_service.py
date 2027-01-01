"""Verify service command arguments without loading the operational dispatcher."""

from Scripts.help_arguments import Note
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils.service_cli import build_cli_parser

MODULE = "python -B -m utils.service_setup"
SCRIPT = "python -B utils/service_setup.py"


def options(entry: str) -> Arguments:
    """Bind the service launcher name to the native command tree and reviewed semantics."""
    parser = build_cli_parser(entry)
    order = "Last occurrence wins. Explicit CLI input only."
    notes = (
        *(
            Note((*path, "-h"), "Switch", "Off", "Use alone.", "None", "Exit during parsing.")
            for path in ((), ("prepare-experiment",), ("run-experiment",), ("run-telegram",))
        ),
        Note(
            ("run-experiment", "arguments"),
            "Script path and remaining strings",
            "No script, launch fails",
            "One ordered sequence. Keep each quoted value together.",
            "Repository telegram.enabled defaults to true.",
            "Worker options do not override launcher configuration.",
        ),
        Note(
            ("run-telegram", "--role"),
            "One case-sensitive role name",
            "No default",
            "Must match provider routing.",
            "None",
            order,
        ),
        Note(
            ("run-telegram", "--env-file"),
            "One absolute path",
            "No default",
            "Quote spaces. Do not put secret values on the command line.",
            "None",
            order,
        ),
    )
    return Arguments(parser, snapshot(parser), notes)
