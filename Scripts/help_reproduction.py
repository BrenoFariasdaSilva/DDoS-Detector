"""Describe local reviewer packaging without reading a profile, checking pins or opening a ZIP."""

import argparse
from dataclasses import replace

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import provenance_notes
from Scripts.parser_metadata import snapshot

ENTRY = "python -B -m Scripts.reproduction"
_REPEAT = "Repeat only with identical text. Quote paths containing spaces. "
_LOCATION = (
    "Use printable nonblank paths outside the checkout, never its ancestors. Avoid links and .. components."
    " Keep the archive, extraction directory and enabled provenance directory separate without nesting."
)
_ARTIFACT = _REPEAT + "The worker expands ~. " + _LOCATION


def _recording() -> tuple[Note, ...]:
    """Adapt the producer switches to optional attempt records and unconditional reviewer byte checks."""
    enable, disable, directory, policy = provenance_notes()
    return (
        replace(
            enable,
            usage=(
                "Repeatable. Both actions write local attempt records, including on verification."
                " A failed operation can leave evidence. Conflicts with --disable-provenance."
            ),
        ),
        replace(
            disable,
            usage=(
                "Repeatable. Skip attempt records only. Archive and source checks still apply."
                " Conflicts with --enable-provenance."
            ),
        ),
        replace(
            directory,
            usage=directory.usage + " " + _LOCATION + " Disabling recording skips provenance writes.",
        ),
        replace(
            policy,
            usage=(
                "Last value wins. Validated even when recording is off. Both policies require identical"
                " archive bytes. This command does not use the policy to select or relax checks."
            ),
        ),
    )


def options(parser: argparse.ArgumentParser) -> Arguments:
    """Bind both reproduction actions to one supplied native parser and its unmodified metadata."""
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone or with an action.", "None", "Exit before artifact access."),
        Note(
            ("action",),
            "One exact action name",
            "Required",
            "Supply once. reproduction-package writes a new ZIP and reads it back."
            " reproduction-verify checks an existing ZIP and can extract verified content."
            " Both rebuild expected bytes from pinned checkout files and compare the entire archive.",
            "None",
            "Make supplies its target name. Do not add another action in ARGS.",
            "Create or verify the fixed local reviewer package.",
        ),
        Note(
            ("--config",),
            "Readable UTF-8 YAML file path",
            "Repository config.yaml if present, otherwise built-in defaults",
            _REPEAT
            + "An explicit file must exist. Relative paths use the working directory."
            " The loader does not expand a literal ~ here. Empty or null YAML uses defaults.",
            "No selector key. Use reproduction and provenance mappings.",
            "The explicit file replaces the default profile. CLI options override the selected settings.",
        ),
        Note(
            ("--reproduction-archive",),
            "File path ending in lowercase .zip",
            "~/.local/state/ddos-detector/reviewer-v1.zip",
            _ARTIFACT
            + " Packaging creates parents and refuses overwrite."
            " Verification requires a regular file with one link. The read limit is 8 MiB.",
            "reproduction.archive",
            "CLI then YAML then built-in path.",
        ),
        Note(
            ("--reproduction-extract",),
            "New directory path, YAML null disables extraction",
            "No extraction",
            _ARTIFACT
            + " Only reproduction-verify accepts this flag."
            " After an exact match, create parents and a new directory, write trusted members and audit the tree."
            " The nested results.zip stays packed. Failure can leave partial output.",
            "reproduction.extract",
            "Verification uses CLI then YAML then default. Packaging ignores the YAML extraction path.",
        ),
        *_recording(),
    )
    return Arguments(parser, snapshot(parser), notes)


def standalone(parser: argparse.ArgumentParser) -> str:
    """Return reviewer usage and complete argument details without a final newline or any worker setup."""
    arguments = options(parser)
    details = render_arguments(parser, arguments.snapshot, arguments.notes)
    return "\n".join(
        (
            parser.format_usage().rstrip(),
            "Run from the repository root. Use -h or --help for offline inspection. Use full option names.",
            "Actual work needs PyYAML and POSIX directory descriptors, no-follow opens and hard links.",
            "ARGS defaults to empty. Its shell-style words follow direct arguments. Quote paths inside ARGS.",
            "Use a YAML mapping or null. Duplicate keys and unknown reproduction or provenance keys fail.",
            "Only reproduction may start with that prefix at the top level. Benchmark settings do not apply.",
            "Check Scripts/reviewer.sha256, pinned sources and destination permissions on failure.",
            "Success prints JSON with a SHA-256 digest. Manual review is required. No upload occurs.",
            f"Example: {ENTRY} reproduction-package --reproduction-archive \"~/review files/package.zip\"",
            (
                f"Example: {ENTRY} reproduction-verify --reproduction-archive \"~/review files/package.zip\""
                " --reproduction-extract \"~/review files/unpacked\""
            ),
            "",
            "Argument details",
            details,
        )
    )
