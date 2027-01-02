"""Bind offline dashboard inspection to the same declarations used by the executable."""

from Scripts.demo_dashboard_help import build_parser
from Scripts.help_arguments import Note
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot


def options() -> Arguments:
    """Record the single inspection action and its aliases without loading the dashboard."""
    parser = build_parser()
    note = Note(("-h",), "Switch", "Off", "Use alone.", "None", "Exit before demo or browser setup.")
    return Arguments(parser, snapshot(parser), (note,))
