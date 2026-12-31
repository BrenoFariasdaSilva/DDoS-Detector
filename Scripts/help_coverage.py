"""Describe the offline Make entry for help and command evidence."""

from Scripts.help_options import options
from Scripts.help_pages import Operation


def coverage_check() -> Operation:
    """Document Make transport independently of the standalone parser and host state."""
    return Operation(
        target="check-help",
        purpose="Check public Make help and exposed argument documentation against local history.",
        unix="venv/bin/python3 -B -W error -m Scripts.make_check_help",
        windows=(
            "venv/Scripts/python.exe -B -W error -m Scripts.make_check_help. POSIX probes unavailable on native"
            " Windows."
        ),
        prerequisites=(
            "No prerequisites in Make. Use a trusted repository root, Python 3.12 development environment, PyYAML,"
            " tree-sitter, tree-sitter-bash, tree-sitter-javascript, complete local Git history and GNU Make on POSIX"
            " for probes."
        ),
        presets="Rollout mode by default. No positional arguments, subcommands or option abbreviations.",
        make="PYTHON is an interpreter path. VENV is a directory, default venv. Set both outside ARGS.",
        environment="OS selects the launcher. ARGS defaults to empty. Command-line ARGS overrides inherited ARGS.",
        yaml="No YAML file or keys apply.",
        precedence="Explicit PYTHON overrides VENV selection. CLI switches override defaults. Request help alone.",
        inputs=(
            "Compare indexed paths with working content at HEAD against the unique local merge base. "
            "Index new files first. Keep files and index stable. No option reads a remote."
        ),
        outputs=(
            "JSON on stdout for this host, including revision, checkout digest, routes, pending pages, "
            "entry counts and exclusions. Unresolved command totals are null. Redirect outside the checkout."
        ),
        effects=(
            "Reads tracked files and Git history. Probes reviewed Make help with shell guards in a temporary directory."
            " No dependency setup, fetch, training, notifications or background jobs."
        ),
        errors=(
            "Python exits 0 on policy success, 1 on coverage failure and 2 for invalid options, history or evidence. "
            "Rollout rejects regressions. Final mode also rejects pending coverage. Make returns nonzero on failure. "
            "Missing origin/main requires an explicit base. Shallow history is unsupported."
        ),
        quoting="Use POSIX shell-style words in ARGS. Pass --help or -h alone for offline Make help.",
        examples=(
            "make check-help",
            "make check-help ARGS='--base 5571a611b6963e2c67962d59d154f91333a0fccd'",
            "make check-help ARGS=--final",
        ),
        arguments=options(),
    )
