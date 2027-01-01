"""Render bot command guidance before loading notification clients or inspecting credentials."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils.telegram_bot_cli import build_cli_parser


def options(prog: str | None = "telegram_bot.py") -> Arguments:
    """Bind reviewed delivery semantics to the shared parser, using the invoked name for None."""
    parser = build_cli_parser(prog)
    notes = (
        Note(("-h",), "Switch", "Usage also appears without arguments", "Use alone.", "None", "Exit during parsing."),
        Note(
            ("--send-test",),
            "Boolean switch without a value",
            "Off, show usage",
            "Repeat for the same single request. Even unique prefixes such as --s can send. Only use with permission to"
            " send a real message. A private outbox entry can trigger background delivery. Acceptance does not confirm"
            " receipt.",
            "No bot CLI key",
            "Explicit switch only. DDOS_NOTIFICATIONS_DISABLED=1 blocks acceptance.",
        ),
    )
    return Arguments(parser, snapshot(parser), notes)


def section(arguments: Arguments) -> str:
    """Render the reviewed actions, rejecting stale or incomplete notes."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Print offline help on a successful help exit and preserve argparse errors for malformed requests."""
    arguments = options(None)
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
            print(
                "\nExample for offline inspection: python telegram_bot.py --help"
                "\nFor an authorized test only: python telegram_bot.py --send-test"
                "\nInstall project dependencies before sending. Set TELEGRAM_API_KEY and CHAT_ID privately."
                " Existing values override .env in the working directory. No YAML is required by the script."
                " Missing credentials can return without queuing. Check diagnostics and verify delivery separately."
                " Successful acceptance may play a local sound on exit. This command does not run the delivery service."
            )
        raise
    arguments.parser.error("request help with -h or --help")
