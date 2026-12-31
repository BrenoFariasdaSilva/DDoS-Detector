"""Describe baseline evaluation options without initializing an experiment."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.parser_metadata import snapshot
from utils.baseline_cli import parser

ENTRY = "python main.py"


def options() -> Arguments:
    """Bind the baseline parser to reviewed defaults and configuration precedence."""
    cli = parser("main.py")
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Exit before operational startup."),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from the script and its arguments",
            "Last value wins. Surrounding whitespace is stripped. Quote spaces.",
            "None for the baseline worker title",
            "CLI then generated name.",
        ),
        Note(
            ("--config",),
            "Existing YAML mapping file, use .yaml or .yml for recovery settings",
            "config.yaml in the working directory if present, otherwise built-in defaults",
            "Last path wins. Quote spaces. Other extensions bypass primary-process supervision.",
            "Selects the configuration file",
            "Explicit CLI path then local discovery.",
        ),
        Note(
            ("--target-column",),
            "Exact nonblank column name in the input",
            "Last column, rejecting ambiguous label candidates",
            "Last value wins. An explicit name scopes results to that target.",
            "dataset.target_column, null for detection. dataset.label_candidates guides detection.",
            "CLI then YAML then detection.",
        ),
        *recovery_notes("main"),
    )
    return Arguments(cli, snapshot(cli), notes)


def section(arguments: Arguments) -> str:
    """Render the shared argument section for standalone output and coverage checks."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Preserve native help and parse errors, appending verified details only on success.

    Call only for a help request. Reject tokens that resemble help but do
    not trigger the parser action. Never fall through to normal startup.
    """
    arguments = options()
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
        raise
    arguments.parser.error("request help with -h or --help")
