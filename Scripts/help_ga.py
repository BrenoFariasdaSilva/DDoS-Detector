"""Explain genetic feature selection without importing the training pipeline."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.parser_metadata import snapshot
from utils.ga_cli import build_cli_parser

_GA = "genetic_algorithm."
_ORDER = "CLI then YAML then built-in default."
_LAST = "Last value wins. "
_SWITCH = "Switch, YAML boolean"


def _inputs() -> tuple[Note, ...]:
    """Distinguish worker discovery, single-file input and training population controls."""
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Display usage and exit during parsing."),
        Note(
            ("--config",),
            "File path ending in .yaml, .yml or .env (case sensitive)",
            "First available config.yaml, config.yml or .env in the working directory",
            _LAST
            + "Use YAML for nested settings. The worker reads dotenv keys as a flat mapping."
            " Selecting an existing .env or other non-YAML file disables OOM supervision even with"
            " --auto-restart-on-oom.",
            "None",
            "An explicit path replaces discovery. Missing or unsupported files give no worker overrides.",
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            _LAST + "Applied before configuration and resolved again after merging.",
            "process_name, runtime.process_name, execution.process_name or genetic_algorithm.process_name",
            "CLI then first configured value in that order then generated title.",
        ),
        Note(
            ("--csv-path",),
            "Readable CSV file path",
            "./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv",
            _LAST + "Supply a file. The sweep reads one CSV directly even though parser help mentions a directory.",
            "paths.csv_path",
            "Nonempty CLI path then nonempty YAML path then built-in file.",
        ),
        Note(
            ("--target-column",),
            "Nonempty column name present in the raw CSV",
            "Final column subject to dataset.label_candidates checks",
            _LAST + "Resolve ambiguous labels explicitly before preprocessing.",
            "dataset.target_column",
            _ORDER,
        ),
        Note(
            ("--files-to-ignore",),
            "Zero or more space-separated filenames or paths",
            "Empty list",
            "Last list replaces earlier lists. Omit values to clear. Exact matches apply to directory discovery only,"
            " so this will not exclude the direct CSV input.",
            "dataset.files_to_ignore",
            _ORDER,
        ),
        Note(
            ("--test-size",),
            "Floating-point fraction between 0 and 1",
            "0.2",
            _LAST + "Clamped to dataset.min_test_fraction and dataset.max_test_fraction (0.05 and 0.50 by default).",
            "dataset.test_size",
            _ORDER,
        ),
    )


def _search() -> tuple[Note, ...]:
    """Give recommended search ranges and explain both forms of early stopping."""
    positive = "Positive integer"
    probability = "Floating-point probability from 0 to 1 inclusive"
    return (
        Note(("--runs",), positive, "5", _LAST + "Repeat for each population size.", "execution.runs", _ORDER),
        Note(("--n-generations",), positive, "200", _LAST + "Upper limit per run.", _GA + "n_generations", _ORDER),
        Note(
            ("--min-pop",),
            positive,
            "20",
            _LAST + "Start the inclusive sweep at or below --max-pop.",
            _GA + "min_pop",
            _ORDER,
        ),
        Note(
            ("--max-pop",),
            positive,
            "20",
            _LAST + "End the inclusive sweep at or above --min-pop.",
            _GA + "max_pop",
            _ORDER,
        ),
        Note(("--cxpb",), probability, "0.5", _LAST + "Apply to pairs.", _GA + "cxpb", _ORDER),
        Note(("--mutpb",), probability, "0.01", _LAST + "Apply to offspring.", _GA + "mutpb", _ORDER),
        Note(
            ("--cv-folds",),
            "Integer >= 2",
            "10",
            _LAST + "Use a holdout when the smallest training class has fewer examples than folds.",
            _GA + "cross_validation.n_folds",
            _ORDER,
        ),
        Note(
            ("--early-stop-acc",),
            "Floating-point accuracy from 0 to 1",
            "0.75",
            _LAST + "Assign worst fitness if an early fold falls below this threshold.",
            _GA + "early_stop.acc_threshold",
            _ORDER,
        ),
        Note(
            ("--early-stop-folds",),
            "Integer >= 0",
            "3",
            _LAST + "Check the first N validation folds. Zero skips the accuracy test.",
            _GA + "early_stop.folds",
            _ORDER,
        ),
        Note(
            ("--early-stop-gens",),
            positive,
            "10",
            _LAST + "Stop after N generations without best F1 improvement.",
            _GA + "early_stop.generations",
            _ORDER,
        ),
    )


def _execution() -> tuple[Note, ...]:
    """Describe execution switches including the supervisor's separate eligibility test."""
    return (
        Note(("--verbose",), _SWITCH, "Off", "Repeatable. Include diagnostic output.", "execution.verbose", _ORDER),
        Note(
            ("--skip-train",),
            _SWITCH,
            "Off",
            "Repeatable. Try evaluating exported artifacts. Training can still run when no model loads.",
            "execution.skip_train_if_model_exists",
            _ORDER,
        ),
        Note(
            ("--no-resume",),
            _SWITCH,
            "Resume enabled",
            "Repeatable. Disables progress reuse and OOM supervision. The supervisor requires execution.resume_progress"
            " to be absent or boolean true.",
            "execution.resume_progress",
            _ORDER,
        ),
        Note(
            ("--no-sound",),
            _SWITCH,
            "Sound enabled",
            "Repeatable. Silence the completion sound.",
            "execution.play_sound",
            _ORDER,
        ),
    )


def _workers() -> tuple[Note, ...]:
    """Explain effective worker bounds and distinguish legacy inputs from supported recovery."""
    group = _GA + "multiprocessing."
    migration = (
        _LAST
        + "Training-v1 rejects any nonempty legacy source because preprocessing changed."
        " Leave both migration paths unset. Enabling caching and resume cannot make these snapshots compatible."
    )
    return (
        Note(
            ("--n-jobs",),
            "Integer -1 (all CPUs) or positive",
            "-1",
            _LAST + "Multiple mask workers use one forest job each unless hybrid scheduling assigns jobs.",
            group + "n_jobs",
            _ORDER,
        ),
        Note(
            ("--cpu-processes",),
            "Positive integer",
            "Available CPUs",
            _LAST
            + "Mask workers are capped by CPU affinity or CPU count, maximum population and any hybrid budget."
            " Windows caps the available count at 61.",
            group + "cpu_processes",
            _ORDER,
        ),
        Note(
            ("--hybrid-cpu-budget",),
            "Positive integer",
            "Off",
            _LAST
            + "Cap at available CPUs and divide forest jobs across active masks. Overrides ordinary job allocation.",
            group + "hybrid_cpu_budget",
            _ORDER,
        ),
        Note(
            ("--ga-performance-candidate",),
            _SWITCH,
            "Off",
            "Repeatable. Requires a hybrid CPU budget and n_jobs set to 1. Applies the CPU quota and reserves jobs.",
            group + "performance_candidate",
            _ORDER,
        ),
        Note(
            ("--migrate-ga-hybrid-from",),
            "Legacy hybrid snapshot directory",
            "Unset",
            migration,
            group + "migrate_hybrid_from",
            _ORDER,
        ),
        Note(
            ("--migrate-ga-v2-from",),
            "Legacy v2 backup directory",
            "Unset",
            migration,
            group + "migrate_v2_from",
            _ORDER,
        ),
    )


def _outputs() -> tuple[Note, ...]:
    """Explain optional monitoring, progress messages and the CSV-relative export rules."""
    return (
        Note(
            ("--no-monitor",),
            _SWITCH,
            "Monitoring enabled",
            "Repeatable. Prevent the background resource monitor from starting.",
            _GA + "resource_monitor.enabled",
            _ORDER,
        ),
        Note(
            ("--monitor-interval",),
            "Integer seconds",
            "30 seconds",
            _LAST + "Monitor waits at least one second. Ignored when monitoring is disabled.",
            _GA + "resource_monitor.interval_seconds",
            _ORDER,
        ),
        Note(
            ("--telegram-progress-pct",),
            "Integer percent",
            "10",
            _LAST
            + "Use 1 to 100 for generation milestones. Nonpositive values suppress milestones only."
            " Delivery also requires telegram.enabled.",
            "telegram.progress_pct",
            _ORDER,
        ),
        Note(
            ("--results_dir",),
            "Directory path",
            "Feature_Analysis/Genetic_Algorithm",
            _LAST
            + "Expand ~ and resolve relative paths against the input CSV directory. Empty uses the default."
            " Training appends Training-v1/<24-character digest of the CSV filename>/ to this root.",
            _GA + "export.results_dir",
            _ORDER,
        ),
        Note(
            ("--results_filename",),
            "Nonempty .csv basename without directories",
            "Genetic_Algorithm_Results.csv",
            _LAST + "Write inside the resolved training directory. The extension check ignores case.",
            _GA + "export.results_filename",
            _ORDER,
        ),
    )


def feature_notes() -> tuple[Note, ...]:
    """Return one reviewed note per genetic search action, including the shared recovery options."""
    return (*_inputs(), *_execution(), *recovery_notes("genetic_algorithm"), *_search(), *_workers(), *_outputs())


def options(prog: str | None = "genetic_algorithm.py") -> Arguments:
    """Bind a fresh parser to its reviewed notes, using the invoked name when prog is None."""
    parser = build_cli_parser(prog)
    return Arguments(parser, snapshot(parser), feature_notes())


def section(arguments: Arguments) -> str:
    """Share one deterministic option listing across standalone help and coverage checks."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Preserve native help and errors, appending reviewed details only on successful help."""
    arguments = options(None)
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
        raise
    arguments.parser.error("request help with -h or --help")
