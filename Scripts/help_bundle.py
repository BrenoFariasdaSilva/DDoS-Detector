"""Describe offline Zenodo packaging and restoration without loading dataset readers."""

import argparse
from pathlib import Path

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments, Operation
from Scripts.parser_metadata import snapshot
from Scripts.zenodo_roots import GENERATED_ROOTS

ENTRY = "python -m Scripts.zenodo_bundle"
_SELECTION = (
    "Use immediate, visible dataset directories under Datasets. Skip links, system metadata and these "
    "generated names (exact, case-insensitive matches only at the root): "
    + ", ".join(GENERATED_ROOTS)
    + ". Nested directories follow normal file rules."
)
_SETTINGS = (
    "MODE defaults to results-only. Use full for private storage including models and traffic. "
    "ZSTD_LEVEL is an integer from 1 to 9 (default 3). DASHBOARD=1 adds verified results-only copies, "
    "any other value or omission disables them."
)


def parser() -> argparse.ArgumentParser:
    """Build the all, dataset and restore commands without reading environment values or files."""
    cli = argparse.ArgumentParser(
        prog=ENTRY,
        description="Prepare or restore local results. See docs/zenodo.md.",
        epilog=f"{_SELECTION} {_SETTINGS} Run at the checkout root. Generation writes to Bundle/ without uploading.",
    )
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("all", help="Combine all eligible datasets in sorted order. Ignore DATASET.")
    commands.add_parser("dataset", help="Package one exact directory name from the required DATASET variable.")
    restore = commands.add_parser("restore", help="Verify a local bundle and extract it outside Datasets.")
    restore.add_argument(
        "folder", type=Path, help="Existing snapshot directory with one manifest and all archive parts."
    )
    restore.add_argument("destination", type=Path, help="New directory outside Datasets with an existing parent.")
    return cli


def options() -> Arguments:
    """Pair each parser action with its order, defaults and source of values for coverage checks."""
    cli = parser()
    notes = tuple(
        Note((*path, "-h"), "Switch", "Off", "Use alone at this command level.", "None", "Exit before work.")
        for path in ((), ("all",), ("dataset",), ("restore",))
    )
    return Arguments(
        cli,
        snapshot(cli),
        (
            *notes,
            Note(("restore", "folder"), "Directory path", "Required", "First, once.", "None", "CLI only."),
            Note(("restore", "destination"), "Directory path", "Required", "Second, once.", "None", "CLI only."),
        ),
    )


def section(arguments: Arguments) -> str:
    """Render the same command tree for standalone help and independent verification."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def _page(command: str) -> Operation:
    """Describe the Make preset and its environment for either all or dataset generation."""
    target = "zenodo-bundle-" + command
    single = command == "dataset"
    selection = ' DATASET="Example Dataset"' if single else ""
    return Operation(
        target=target,
        purpose="Prepare one local snapshot of " + ("one named dataset." if single else "all eligible datasets."),
        unix=f"python3 -m Scripts.zenodo_bundle {command}",
        windows="python -m Scripts.zenodo_bundle " + command + " (requires lsof, use a POSIX environment)",
        prerequisites="Use the Git checkout root with Python 3.12, Git, lsof and Zstandard CLI 1.5 or newer 1.x.",
        presets=f"Make supplies {command}. No script arguments via ARGS. Other subcommands below are standalone only.",
        make="Set PYTHON_CMD to override python3. "
        + ("DATASET requires one exact name." if single else "DATASET is ignored."),
        environment=_SETTINGS,
        yaml="None.",
        precedence=(
            "Make assignments override inherited environment values, then built-in defaults. Zero is invalid for"
            " ZSTD_LEVEL."
        ),
        inputs=_SELECTION,
        outputs="A new Bundle/ snapshot with JSON manifest, compressed tar archive or parts and optional dashboard.",
        effects="Runs offline in the foreground. Reads files and checks active writers. No upload.",
        errors=(
            "Missing datasets, changing files, invalid mode or compression level and insufficient space stop"
            " generation."
        ),
        quoting="Quote names with spaces. Supply Make assignments outside ARGS.",
        examples=(f"make {target}{selection}", f"make {target}{selection} MODE=full ZSTD_LEVEL=5 DASHBOARD=1"),
        arguments=options(),
    )


def combined() -> Operation:
    """Supply the combined snapshot page without a dataset override."""
    return _page("all")


def individual() -> Operation:
    """Supply the single snapshot page with a quoted dataset name."""
    return _page("dataset")
