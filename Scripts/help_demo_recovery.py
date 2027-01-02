"""Describe the fixed CPU recovery exercise from native declarations without starting a supervisor."""

from dataclasses import replace

import demo_recovery
from Scripts.help_arguments import Note
from Scripts.help_pages import Arguments
from Scripts.help_recovery import provenance_notes
from Scripts.parser_metadata import snapshot

_PRIORITY = "CLI overrides the selected YAML, then the default applies. Repeated CLI values must agree."


def _recording() -> tuple[Note, ...]:
    """Separate optional demo manifests from mandatory receipts and the coordinator-only policy setting."""
    enable, disable, directory, policy = provenance_notes()
    return (
        replace(
            enable,
            usage=(
                "Repeatable. Conflicts with --disable-provenance. Verify a distinct demo manifest for each"
                " profile execution, including the cache hit after restart."
            ),
        ),
        replace(
            disable,
            usage=(
                "Repeatable. Conflicts with --enable-provenance. Skip manifests only."
                " The simulation still writes attempt receipts and checks fit counts and checkpoint hashes."
            ),
        ),
        replace(
            directory,
            usage=(
                directory.usage
                + " Enabled recording passes an absolute path to workers. Keep it separate from the recovery"
                " parent without nesting either way. Avoid root, links and .. components."
            ),
        ),
        replace(
            policy,
            usage=(
                "Last value wins. Validated even when recording is disabled. The coordinator forwards only"
                " the recording switch and enabled directory to workers. Both policies run the same checks."
            ),
        ),
    )


def options() -> Arguments:
    """Pair a fresh demo recovery parser with its snapshot and ordered guidance for offline Make rendering."""
    parser = demo_recovery.build_parser("demo_recovery.py")
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone for offline inspection.", "None", "Exit before recovery setup."),
        Note(
            ("--config",),
            "Readable UTF-8 YAML file path",
            "Working directory config.yaml if present, otherwise built-in defaults",
            "Repeat only with identical text. Quote spaces. An explicit file must exist. A literal ~ stays"
            " unexpanded. Empty or null YAML uses defaults. Duplicate keys and unknown fields in the two"
            " supported sections fail.",
            "No selector key. Use demo_recovery and provenance mappings.",
            "The explicit file replaces config.yaml. Workers receive resolved flags in private directories.",
        ),
        Note(
            ("--recovery-output",),
            "Nonblank directory path without NUL",
            "~/.local/state/ddos-detector/recovery-demo",
            "Quote spaces. The coordinator expands ~ and resolves relative paths from the working directory."
            " Use a parent outside the checkout. Avoid root, links and .. components. Create missing parents"
            " and a new private exercise-* directory. Success writes verified.json and prints JSON."
            " Prior runs remain intact. Failed runs can leave partial evidence.",
            "demo_recovery.output",
            _PRIORITY,
        ),
        Note(
            ("--first-profile",),
            "String, tiny for 64 synthetic rows or small for 128",
            "tiny",
            "The control fits both profiles in the selected order. Restart and cancellation simulate a memory"
            " failure after the first checkpoint. One immediate retry reuses that profile without refitting"
            " and fits the other. Cancellation interrupts the scheduled restart before a second launch.",
            "demo_recovery.first_profile",
            _PRIORITY + " The demo.profile setting does not select recovery profiles.",
        ),
        Note(
            ("--worker-seconds",),
            "Integer 5–120 seconds per worker inclusive. YAML booleans are invalid.",
            "60",
            "Repeat only with equal parsed integers. Each worker sets a cooperative alarm for this budget."
            " Its separate exit timer starts before worker imports with two extra seconds."
            " Each scenario allows two such extended budgets plus 15 seconds for coordination."
            " During a scenario SIGINT or SIGTERM requests a cooperative stop. The caller waits for its child.",
            "demo_recovery.worker_seconds",
            _PRIORITY,
        ),
        *_recording(),
    )
    return Arguments(parser, snapshot(parser), notes)
