"""Collect WGAN-GP argument contracts without starting the worker or loading configuration."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.help_wgangp_data import data_notes
from Scripts.help_wgangp_inputs import input_notes
from Scripts.help_wgangp_model import model_notes
from Scripts.help_wgangp_quality import quality_notes
from Scripts.help_wgangp_runtime import runtime_notes
from Scripts.help_wgangp_sampling import sampling_notes
from Scripts.help_wgangp_training import training_notes
from Scripts.parser_metadata import snapshot
from utils.wgangp_cli import build_cli_parser


def wgangp_notes() -> tuple[Note, ...]:
    """Return one note per native action, with shared recovery controls immediately after help."""
    help_note, *inputs = input_notes()
    return (
        help_note,
        *recovery_notes("wgangp"),
        *inputs,
        *training_notes(),
        *runtime_notes(),
        *model_notes(),
        *sampling_notes(),
        *quality_notes(),
        *data_notes(),
    )


def options(prog: str | None = "wgangp.py") -> Arguments:
    """Capture the shared WGAN-GP parser with a stable command name or the invoked name for None."""
    parser = build_cli_parser(prog)
    return Arguments(parser, snapshot(parser), wgangp_notes())


def section(arguments: Arguments) -> str:
    """Check every WGAN-GP declaration and render its corresponding guidance."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Exit with native usage errors or detailed help before loading any worker dependencies."""
    arguments = options(None)
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nSupervision")
            print(
                "OOM recovery checks --config or config.yaml then config.yaml.example. "
                "Training from scratch prevents retries in train and both modes. "
                "Generation requires resumable unique generation for retries in gen and both modes."
            )
            print("\nArgument details")
            print(section(arguments))
        raise
    arguments.parser.error("request help with -h or --help")
