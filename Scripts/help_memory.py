"""Explain the standalone Stacking memory diagnostic without reading process state."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils.stacking.memory_cli import build_cli_parser

ENTRY = "python -B -m utils.stacking.memory_telemetry"


def options(prog: str | None = ENTRY) -> Arguments:
    """Pair the live probe declarations with operating limits. None selects the invoked name."""
    parser = build_cli_parser(prog)
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Exit during parsing."),
        Note(("id",), "Positive integer", "Required", "One task of the verified process.", "None", "CLI only."),
        Note(
            ("--tgid",),
            "Positive integer PID",
            "Required",
            "Use the leader from a trusted phase record. Both real and effective leader UID must match your real UID.",
            "None",
            "Last value wins.",
        ),
        Note(
            ("--started",),
            "Float, seconds since the Unix epoch",
            "Required",
            "Keep every digit from the same record. Exact equality with leader creation time guards against PID reuse.",
            "None",
            "Last value wins.",
        ),
        Note(
            ("--threshold-percent",),
            "Float, 0 through 100 inclusive",
            "90 percent",
            "Estimate headroom before commitments. Zero is explicit. This grants no capacity.",
            "None",
            "Last value wins, otherwise the built-in default.",
        ),
        Note(
            ("--json",),
            "Switch",
            "Off, text in GiB",
            "Repeat for the same effect. JSON includes byte counts and best-effort free output.",
            "None",
            "Presence selects JSON.",
        ),
    )
    return Arguments(parser, snapshot(parser), notes)


def section(arguments: Arguments) -> str:
    """Render the reviewed probe options, rejecting missing or inconsistent declarations."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Parse help tokens offline, exiting with argparse status 0 for help or 2 for invalid input."""
    arguments = options(None)
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
            print(
                "\nFor sampling install psutil and use Linux procfs. No YAML or environment overrides."
                " Identity is checked before and after sequential reads. If rejected, recheck the phase record."
                " Measurements are neither atomic nor estimates of reclaimable bytes."
                " The probe writes only to stdout on success and tries /usr/bin/free -h for up to three seconds."
                " Cgroup v2 data and free output may be unavailable. No process control or logs."
                "\nExample with trusted phase values in shell variables"
            )
            print(ENTRY + ' "$ID" --tgid "$TGID" --started "$STARTED" --threshold-percent 90 --json')
        raise
    arguments.parser.error("request help with -h or --help")
