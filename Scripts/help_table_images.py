"""Verify the table renderer's module and file invocations from one native parser."""

from Scripts.help_arguments import Note
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils.table_images import build_cli_parser

MODULE = "python -B -m utils.table_images"
SCRIPT = "python -B utils/table_images.py"


def options(entry: str) -> Arguments:
    """Bind table-image flags to each offline launcher without checking the browser environment."""
    parser = build_cli_parser(entry)
    order = "Last occurrence wins. No YAML or Make overrides."
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Exit during parsing."),
        Note(
            ("--render",),
            "Two paths, HTML then PNG",
            "Absent, run preflight",
            "Use trusted local HTML. Each occurrence replaces both paths.",
            "None",
            order,
        ),
        Note(
            ("--timeout-ms",),
            "Integer milliseconds",
            "30000",
            "Applies to direct rendering. Zero leaves the parent process timeout intact.",
            "None",
            order,
        ),
        Note(
            ("--backend",),
            "String, managed, channel:NAME or executable:PATH",
            "managed",
            "Only applies with --render. No automatic fallback in the child.",
            "None",
            order,
        ),
    )
    return Arguments(parser, snapshot(parser), notes)
