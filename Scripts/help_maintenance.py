"""Bind fixed maintenance scripts to their single offline help action."""

from Scripts.help_arguments import Note
from Scripts.help_pages import Arguments
from Scripts.maintenance_help import build_parser
from Scripts.parser_metadata import snapshot


def options(name: str) -> Arguments:
    """Capture one script's native parser with the same basename used in direct and module launches."""
    parser = build_parser(name, name + ".py")
    help_note = Note(("-h",), "Switch", "Off", "Use alone.", "None", "Exit before maintenance imports.")
    return Arguments(parser, snapshot(parser), (help_note,))
