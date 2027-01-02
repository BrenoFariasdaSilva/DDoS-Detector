"""Describe CPU demo options from their native parser without loading the scientific runtime."""

from dataclasses import replace

import demo
from Scripts.help_arguments import Note
from Scripts.help_pages import Arguments
from Scripts.help_recovery import provenance_notes
from Scripts.parser_metadata import snapshot

_PRIORITY = "CLI overrides the selected YAML, then the built-in default applies."


def _recording() -> tuple[Note, ...]:
    """Distinguish optional CPU run evidence from mandatory prediction and export checks."""
    enable, disable, directory, policy = provenance_notes()
    return (
        replace(
            enable,
            usage="Repeatable. Conflicts with --disable-provenance. Record and verify a manifest even on replay.",
        ),
        replace(
            disable,
            usage="Repeatable. Conflicts with --enable-provenance. Skip manifests only. Still verify cached results.",
        ),
        replace(
            directory,
            usage=(
                directory.usage
                + " Use a separate private path without nesting it inside demo output or vice versa."
                " Avoid root, links and .. components. The path must be nonblank even when disabled."
            ),
        ),
        replace(
            policy,
            usage="Last value wins. Validated even when recording is disabled. Both policies use the same demo checks.",
        ),
    )


def options() -> Arguments:
    """Pair a fresh CPU parser and snapshot with ordered guidance for offline Make rendering."""
    parser = demo.build_parser("demo.py")
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone for offline inspection.", "None", "Exit before demo setup."),
        Note(
            ("--config",),
            "Readable UTF-8 YAML file path",
            "Working directory config.yaml if present, otherwise built-in defaults",
            "Repeat only with equal parsed paths. Quote spaces. An explicit file must exist. A literal ~ stays"
            " unexpanded. Empty or null YAML uses defaults. Duplicate keys and unknown fields in demo or"
            " provenance fail.",
            "No selector key. Use demo and provenance mappings.",
            "The explicit file replaces config.yaml.",
        ),
        Note(
            ("--demo-profile",),
            "String, tiny or small for synthetic rows or wine for the bundled dataset",
            "tiny",
            "Repeat only with identical values. The reviewer package excludes the Wine adapter and data.",
            "demo.profile",
            _PRIORITY,
        ),
        Note(
            ("--demo-output",),
            "Nonblank directory path without NUL",
            "~/.local/state/ddos-detector/demo",
            "Repeat only with identical text. Quote spaces. Expand ~ and resolve relative paths from the"
            " working directory. Use a private parent outside the checkout. Avoid root, links and .. components."
            " Create missing directories. A busy profile lock fails immediately. Expect fixture and prediction"
            " JSON, CSV caches, a JSON report and JSON on stdout.",
            "demo.output",
            _PRIORITY,
        ),
        Note(
            ("--fresh",),
            "Switch, YAML boolean true",
            "Resume",
            "Repeatable. Conflicts with --resume. Insert a new unique directory before v1-<profile>."
            " Preserve prior results, including conflicting or incomplete evidence.",
            "demo.fresh",
            _PRIORITY,
        ),
        Note(
            ("--resume",),
            "Switch, YAML boolean false",
            "Resume",
            "Repeatable. Conflicts with --fresh. Use v1-<profile> directly under the selected output parent."
            " Fit if no predictions or exports exist. Replay verified predictions without refitting."
            " Conflicting exports or exports without predictions fail. Preserve the directory and use --fresh.",
            "demo.fresh",
            _PRIORITY + " Explicit false overrides YAML true.",
        ),
        *_recording(),
    )
    return Arguments(parser, snapshot(parser), notes)
