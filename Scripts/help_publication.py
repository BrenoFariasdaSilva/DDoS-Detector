"""Describe Zenodo sources and actions without reading credentials or launching services."""

import argparse
from pathlib import Path

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments, Operation
from Scripts.parser_metadata import snapshot

ENTRY = "python -m Scripts.zenodo_publish"


def source_parser() -> argparse.ArgumentParser:
    """Create the shared source selector before attaching the mutually exclusive action flags."""
    parser = argparse.ArgumentParser(
        prog=ENTRY,
        description="Select and verify local snapshots and optionally deposit them on Zenodo.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--bundle",
        type=Path,
        action="append",
        help="Existing snapshot directory (repeat with an explicit action)",
    )
    source.add_argument(
        "--confirm-caida",
        metavar="DOI",
        help="Record a received CAIDA confirmation locally",
    )
    source.add_argument("--dataset")
    source.add_argument("--all", action="store_true", help="Generate one combined bundle")
    source.add_argument("--separate", action="store_true", help="Generate one bundle per dataset")
    source.add_argument(
        "--check-config",
        action="store_true",
        help="Check local token and owner settings offline",
    )
    source.add_argument(
        "--check-account",
        action="store_true",
        help="Check the authenticated Zenodo account without uploading",
    )
    return parser


_ACTIONS = {
    "--draft-only": "Upload results to a community draft without submitting it.",
    "--publish": "Request publication after approval of the exact manifest and community checks.",
    "--dry-run": "Verify locally without contacting Zenodo. Generation still creates snapshots.",
}


def options(parser: argparse.ArgumentParser | None = None) -> Arguments:
    """Bind notes to the live parser or reconstruct its independently checked offline action group."""
    if parser is None:
        parser = source_parser()
        action = parser.add_mutually_exclusive_group()
        for flag in _ACTIONS:
            action.add_argument(flag, dest="action", action="store_const", const=flag[2:])
    standalone = "Run alone without an action."
    once = "Repeating the same switch has no additional effect."
    source = "Explicit source replaces the menu."
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Exit before operations."),
        Note(
            ("--bundle",),
            "Directory path",
            "None",
            "Process in supplied order. Multiple paths require an action.",
            "None",
            source,
        ),
        Note(
            ("--confirm-caida",),
            "Exact version DOI string in the local journal",
            "None",
            standalone + " Last value wins. Never sends a form.",
            "None",
            source,
        ),
        Note(
            ("--dataset",),
            "Exact discovered directory name",
            "None",
            "Last name wins. Quote spaces.",
            "None",
            source,
            "Generate one results-only snapshot for the named dataset.",
        ),
        Note(("--all",), "Switch", "Off", once + " Results-only.", "None", source),
        Note(
            ("--separate",),
            "Switch",
            "Off",
            once + " Results-only in sorted dataset order.",
            "None",
            source,
        ),
        Note(
            ("--check-config",),
            "Switch",
            "Off",
            standalone + " " + once,
            "None",
            source,
        ),
        Note(
            ("--check-account",),
            "Switch",
            "Off",
            standalone + " " + once + " May record the verified owner locally.",
            "None",
            source,
        ),
        *(
            Note(
                (flag,),
                "Switch",
                "Prompt on a terminal, required for unattended bundle processing",
                once + " Before or after the source.",
                "None",
                "Explicit action replaces the prompt.",
                description,
            )
            for flag, description in _ACTIONS.items()
        ),
    )
    return Arguments(parser, snapshot(parser), notes)


def section(arguments: Arguments) -> str:
    """Render the reviewed argument text for both native help and coverage checks."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def publication() -> Operation:
    """Describe the interactive menu, unattended actions and local effects of the Make publisher."""
    return Operation(
        target="zenodo-publish",
        purpose="Generate or verify local snapshots and optionally deposit results with the project Zenodo community.",
        unix="python3 -m Scripts.zenodo_publish followed by ARGS",
        windows=None,
        prerequisites=(
            "macOS or Linux, Python 3.12 and the checkout root. Bundles need Zstandard CLI 1.5 or newer 1.x. Generation"
            " also needs Make, Git and lsof."
        ),
        presets=(
            "Without a source, use the interactive menu. Noninteractive bundle processing requires one source and one"
            " action. Full bundles are local only."
        ),
        make="Pass trusted options through command-line ARGS (default empty). PYTHON_CMD overrides python3.",
        environment=(
            "ZENODO_ACCESS_TOKEN is required for account checks and uploads. NO_COLOR=1 disables color. ZSTD_LEVEL"
            " defaults to 3 (integer 1 to 9) for generation."
        ),
        yaml="None.",
        precedence=(
            "Process token precedes the checkout .env, even when empty (an error). Keep credentials out of ARGS."
        ),
        inputs=(
            "Use Datasets/ to generate or select an existing snapshot directory. Review each manifest and"
            " redistribution rights before publication."
        ),
        outputs=(
            "Generation writes Bundle/ snapshots. Verification prints a preview. Local journals, owner and review files"
            " live in .zenodo-local/."
        ),
        effects=(
            "Foreground. Generation writes files even on dry runs. Upload plans check the account first. Publication"
            " may submit for community review."
        ),
        errors=(
            "For inconsistent Statistics reports check the manifest and regenerate the complete set. After uncertain"
            " uploads reconcile the journal and remote draft before retrying."
        ),
        quoting="Quote paths and names with spaces inside ARGS. Put Make assignments outside ARGS.",
        examples=(
            "make zenodo-publish",
            'make zenodo-publish ARGS="--separate --dry-run"',
            "make zenodo-publish ARGS=\"--dataset 'Example Dataset' --dry-run\"",
        ),
        arguments=options(),
    )
