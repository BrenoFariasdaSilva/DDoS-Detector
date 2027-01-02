"""Describe the three foreground Make recipes for reviewer archives and CPU benchmarks."""

from Scripts import help_benchmark, help_reproduction, reproduction
from Scripts.help_pages import Operation
from utils import benchmark_options

_MAKE = (
    "PYTHON_CMD selects one executable, default python3 on Unix. The unsupported Windows recipe tries python."
    " Set it outside ARGS. Neither VENV nor PYTHON selects this interpreter."
    " Runs in the foreground with bytecode writes disabled and warnings treated as errors. DETACH has no effect."
    " Make freezes and exports literal ARGS without inserting them into the recipe."
)
_ENV = (
    "PATH locates a bare executable. HOME affects ~ expansion. Command-line ARGS replaces inherited ARGS,"
    " default empty. Python appends the POSIX shlex.split words after the recipe arguments."
)
_PRIORITY = (
    "CLI options in ARGS override the selected YAML file, then built-in defaults apply."
    " Use full names. Ask for -h or --help alone in command-line ARGS for offline Make help."
)
_QUOTING = (
    "In a POSIX shell, single-quote the ARGS assignment value and double-quote paths with spaces inside."
    " Separate options with spaces. Omit a standalone -- separator. Unbalanced quotes fail."
)
_ARCHIVE = '--reproduction-archive "~/review files/package.zip"'


def reviewer(target: str) -> Operation:
    """Bind the exact Make action to its fixed reviewer payload, rejecting unrelated targets before rendering."""
    if target not in (reproduction.CREATE, reproduction.VERIFY):
        raise ValueError("Unknown reviewer action")
    package = target == reproduction.CREATE
    example = _ARCHIVE if package else _ARCHIVE + ' --reproduction-extract "~/review files/unpacked"'
    return Operation(
        target=target,
        purpose=(
            "Create and read back a private reviewer ZIP from approved checkout files."
            if package
            else "Require an exact match to the approved reviewer ZIP before any optional extraction."
        ),
        unix=f"python3 -B -W error -m Scripts.reproduction {target}",
        windows=None,
        prerequisites=(
            "No Make prerequisites or automatic installs. Use the repository root, Python with PyYAML and POSIX"
            " directory descriptors and no-follow opens. Packaging also requires hard links."
        ),
        presets=f"Make supplies {target} as the required action. No extra flags. Do not repeat the action.",
        make=_MAKE,
        environment=_ENV,
        yaml=(
            "Repository config.yaml or --config. Use a mapping or null. Only reproduction may start with"
            " that prefix. Unknown reproduction or provenance fields and duplicate keys fail."
            " Benchmark settings do not apply. The bundled config.yaml uses a fixed demo profile."
        ),
        precedence=_PRIORITY,
        inputs=(
            "Both actions read Scripts/reviewer.sha256, Scripts/reviewer.md and the pinned files."
            + (" Choose an unused ZIP path." if package else " Supply the existing ZIP or use the default path.")
        ),
        outputs=(
            "Success prints JSON with the pinned source commit, SHA-256, member count and extraction status."
            " The archive includes SOURCE.json, SHA256SUMS and a nested results.zip."
        ),
        effects=(
            "Publish locally by linking a private temporary file without replacing an existing archive."
            if package
            else "The archive stays unchanged. Check reproduction.extract before running as YAML can request writes."
        )
        + " Both actions record provenance by default. No upload occurs. Review manually before distribution.",
        logs="JSON on stdout, diagnostics on stderr. No Make log or background launcher.",
        errors=(
            "Check quoting, permissions, source pins and separate paths. Treat any byte or metadata mismatch"
            " as a failed verification. Do not distribute failed or partial output."
        ),
        quoting=_QUOTING,
        examples=(f"make {target} help", f"make {target} ARGS='{example}'"),
        arguments=help_reproduction.options(reproduction.build_parser(help_reproduction.ENTRY)),
    )


def benchmark() -> Operation:
    """Explain measurement and offline installation risks while binding only the native benchmark declarations."""
    return Operation(
        target="benchmark-pipeline",
        purpose="Verify CPU timings, cache reuse, resume, exports and worker scaling on isolated fixtures.",
        unix="python3 -B -W error -m Scripts.benchmark_pipeline",
        windows=None,
        prerequisites=(
            "No Make prerequisites. Run from the repository root with POSIX directory descriptors,"
            " the Unix resource module and project dependencies including psutil, PyYAML and scikit-learn."
            " Installation and complete require CPython 3.12 on Linux x86_64 or macOS arm64."
        ),
        presets="No injected action or profile. The default local profile includes both pipeline and scaling.",
        make=_MAKE,
        environment=(
            _ENV
            + " Measured children use isolated HOME and TMPDIR, hide CUDA devices, disable notifications"
            " and limit common numerical thread pools to one thread."
        ),
        yaml=(
            "Repository config.yaml or --config. Use a mapping. Unknown benchmark, demo_setup or provenance"
            " fields and duplicate keys fail. Reproduction settings do not apply."
        ),
        precedence=(
            _PRIORITY
            + " Setup validates demo_setup even with overrides. Installation forces offline mode"
            " and a temporary parent regardless of demo_setup.offline and demo_setup.parent."
        ),
        inputs=(
            "All profiles validate the grids and limits. Installation and complete need prepared local assets"
            " matching requirements-demo.lock and the browser pin. Preparing them separately requires downloads."
        ),
        outputs=(
            "Find the private run directory on stderr and success JSON on stdout. Keep environment.json,"
            " round profiles, timings, artifacts and summary.json private. Failures may leave partial evidence."
        ),
        effects=(
            "Runs foreground workers and samples CPU, memory and storage. Installation and complete install"
            " packages from local wheels and launch a browser smoke test in each round."
            " The temporary environment is removed after the round."
        ),
        logs="Each measured case captures .stdout and .stderr files under its round directory.",
        errors=(
            "Check CPU budget, remaining disk, case logs, sample quality and stage time limits."
            " Non-comparable results block aggregation. Use comma-separated grids without spaces or negative values."
        ),
        quoting=_QUOTING,
        examples=(
            "make benchmark-pipeline help",
            "make benchmark-pipeline ARGS='--benchmark-profile pipeline --benchmark-repetitions 1'",
            """make benchmark-pipeline ARGS='--benchmark-profile scaling --benchmark-output "~/bench runs"'""",
        ),
        arguments=help_benchmark.options(benchmark_options.build_parser(help_benchmark.ENTRY)),
    )
