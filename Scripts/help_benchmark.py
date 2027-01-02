"""Describe offline CPU benchmark plans without reading profiles, probing hardware or launching workers."""

import argparse
from dataclasses import replace

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import provenance_notes
from Scripts.parser_metadata import snapshot

ENTRY = "python -B -m Scripts.benchmark_pipeline"
_PRIORITY = "CLI overrides YAML, then the default. Repeated CLI values must agree after parsing."
_GRID = "CLI comma-separated digits without spaces or signs, YAML integer list. Use 1–6 distinct values"
_PATHS = (
    "Quote spaces. Use separate, non-nested directories outside the checkout for output, assets and enabled"
    " provenance. Avoid filesystem roots, links and .. components."
)


def _limit(key: str, bounds: str, default: str, usage: str) -> Note:
    """Pair an inclusive integer budget with its hyphenated CLI spelling and underscored YAML field."""
    flag = "--benchmark-" + key.replace("_", "-")
    return Note((flag,), "Integer " + bounds + " inclusive", default, usage, "benchmark." + key, _PRIORITY)


def _recording() -> tuple[Note, ...]:
    """Distinguish optional benchmark provenance from mandatory case evidence and replay requirements."""
    enable, disable, directory, policy = provenance_notes()
    record = "Repeatable. Record coordinator and per-round worker provenance. Conflicts with --disable-provenance."
    skip = "Repeatable. Retain mandatory timings, artifacts and comparisons. Conflicts with --enable-provenance."
    replay = (
        "Last value wins even with recording disabled. Only scaling and installation allow strict."
        " Synthetic analysis lacks the original manifests needed for strict replay."
    )
    return (
        replace(enable, usage=record),
        replace(disable, usage=skip),
        replace(directory, usage=directory.usage + " " + _PATHS),
        replace(policy, usage=replay),
    )


def options(parser: argparse.ArgumentParser) -> Arguments:
    """Bind the supplied benchmark parser to profile selection, CPU grids, stage budgets and evidence controls."""
    notes = (
        Note(("-h",), "Switch", "Off", "Use alone or with options.", "None", "Exit before plan validation."),
        Note(
            ("--config",),
            "Readable UTF-8 YAML file path",
            "Repository config.yaml if present, otherwise built-in defaults",
            "Quote spaces. Explicit files must exist. Relative paths use the working directory."
            " A literal ~ stays unexpanded. Repeated paths must agree.",
            "No selector key. Use benchmark, demo_setup and provenance mappings.",
            "The explicit file replaces the default file. CLI values override its settings.",
        ),
        Note(
            ("--demo-assets",),
            "Printable nonblank directory path, ~ expands",
            "~/.local/share/ddos-detector/assets-{sys.platform}-{platform.machine()}",
            "Only installation and complete accept this flag. Prepare local wheels and pinned chromium.zip"
            " separately with make demo-assets on the same platform. "
            + _PATHS,
            "demo_setup.assets",
            _PRIORITY + " Other profiles ignore the configured asset path.",
        ),
        Note(
            ("--benchmark-profile",),
            "String, local, pipeline, scaling, installation or complete",
            "local",
            "Pipeline checks fresh, cached and interrupted/resumed demo runs, export and synthetic analysis."
            " Scaling compares synthetic forest runs against one worker. Local runs both."
            " Installation measures offline bootstrap and checks the interpreter. Complete bootstraps first"
            " and uses the new environment for both workloads.",
            "benchmark.profile",
            _PRIORITY,
        ),
        Note(
            ("--benchmark-output",),
            "Printable nonblank parent directory path, ~ expands",
            "~/.local/state/ddos-detector/benchmarks",
            "Create parents and a private benchmark-* directory. Failures can leave partial evidence. " + _PATHS,
            "benchmark.output",
            _PRIORITY,
        ),
        Note(
            ("--benchmark-sizes",),
            _GRID + " from 128 to 50000",
            "512,2048",
            "Synthetic rows per scaling case before a stratified 25% test split. Preserve list order.",
            "benchmark.sizes",
            _PRIORITY,
        ),
        Note(
            ("--benchmark-workers",),
            _GRID + " from 1 to 8 including 1",
            "1",
            "Establish a serial reference before rotating order. Respect the CPU budget including affinity"
            " and cgroup limits where available.",
            "benchmark.workers",
            _PRIORITY,
        ),
        _limit("warmups", "0–3", "0", "Check and save preliminary rounds but exclude them from summary statistics."),
        _limit("repetitions", "1–10", "3", "Aggregate measured rounds only after verifying comparable results."),
        _limit(
            "seconds",
            "1–7200",
            "900",
            "Share wall seconds across warmups and measured rounds."
            " Check at stage boundaries. A running stage may overrun.",
        ),
        _limit(
            "sample_ms",
            "10–1000",
            "50",
            "Wait this many milliseconds between process tree RSS samples."
            " Missing samples can fail a case. Sparse or partial sampling can suppress peak summaries.",
        ),
        _limit("trees", "1–128", "16", "Set the random forest estimator count for scaling only."),
        *_recording(),
    )
    return Arguments(parser, snapshot(parser), notes)


def standalone(parser: argparse.ArgumentParser) -> str:
    """Return standalone usage and complete benchmark notes with no trailing newline or runtime dependencies."""
    arguments = options(parser)
    return "\n".join(
        (
            parser.format_usage().rstrip(),
            "Run at the repository root. Use -h or --help offline. Use full names and no positional arguments.",
            "ARGS defaults to empty. Shell-style words follow direct options. Quote paths inside ARGS.",
            "Use a YAML mapping. Duplicate keys and unknown benchmark, demo_setup or provenance fields fail.",
            "All profiles validate effective grids and limits. YAML booleans cannot replace integers.",
            "Real runs need project dependencies including psutil and PyYAML. Workers use isolated homes.",
            "Installation and complete require CPython 3.12 on Linux x86_64 or macOS arm64 and prepared assets.",
            "Each such round installs offline in a temporary environment and launches a browser smoke test.",
            "Setup overrides demo_setup.parent and demo_setup.offline with a temporary path and offline mode.",
            "Keep hardware, versions, logs and timing files private. See stderr for the path and stdout for JSON.",
            f'Example: {ENTRY} --benchmark-profile scaling --benchmark-sizes 512 --benchmark-output "~/bench runs"',
            f'Example: {ENTRY} --benchmark-profile pipeline --benchmark-repetitions 1',
            "",
            "Argument details",
            render_arguments(parser, arguments.snapshot, arguments.notes),
        )
    )
