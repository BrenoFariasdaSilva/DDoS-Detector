"""Describe PCA arguments independently of the worker, fitted models and live configuration."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.parser_metadata import snapshot
from utils.pca_cli import build_cli_parser

_LAST = "Last value wins. "
_SWITCH = "Switch, YAML boolean"
_ORDER = "Explicit CLI then YAML then built-in default."


def _inputs() -> tuple[Note, ...]:
    """Distinguish configuration sources, the initial process title and the required dataset."""
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Display usage and exit during parsing."),
        Note(
            ("--config",),
            "Path to a YAML mapping",
            "Worker and provenance look beside pca.py for config.yaml then config.yaml.example, then use defaults",
            _LAST
            + "The supervisor checks only config.yaml in the working directory by default. An explicitly"
            " selected existing file without a .yaml or .yml suffix (case insensitive) disables OOM supervision.",
            "None",
            "A nonempty path replaces discovery. Resolve relative to the working directory. Missing files fail.",
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            _LAST + "Requires setproctitle. The parser applies this title and removes it from the returned settings.",
            "process_name, runtime.process_name, execution.process_name or pca.process_name",
            "After merging, main replaces the CLI title for itself and pool workers with the first configured"
            " name in that order or the generated title.",
        ),
        Note(
            ("--dataset_path",),
            "Readable labeled CSV file path",
            "Unset. Supply a path by CLI or YAML",
            _LAST + "Quote spaces. Use an absolute path or a path relative to the working directory.",
            "pca.execution.dataset_path",
            _ORDER,
        ),
        Note(
            ("--target-column",),
            "Exact nonblank column name",
            "Final column subject to dataset.label_candidates and ambiguity checks",
            _LAST + "Use the raw header before preprocessing. Quote names containing spaces.",
            "dataset.target_column",
            _ORDER,
        ),
    )


def _projection() -> tuple[Note, ...]:
    """Separate the single-count override from list filtering, training folds and fitted preprocessing."""
    scale = "pca.preprocessing.scale_data"
    remove = "pca.preprocessing.remove_zero_variance"
    paired = "The last switch in this pair wins. Omit both to retain YAML or the default."
    return (
        Note(
            ("--n_components",),
            "Positive integer",
            "8 for the scalar setting only. The list drives the sweep",
            _LAST + "Replace the scalar and list with one count. Even a malformed --n_components_list is ignored.",
            "pca.dimensionality.n_components and pca.dimensionality.n_components_list",
            "An explicit single count wins in either order. A YAML scalar alone leaves the list intact.",
        ),
        Note(
            ("--n_components_list",),
            "Comma-separated positive integers or YAML list of positive integers",
            "8, 16, 32, 64",
            _LAST
            + "Trim CLI entries and skip empty fields. Keep first occurrences in order. Drop counts exceeding"
            " the row count or retained predictor count of any training fold. At least one count must survive.",
            "pca.dimensionality.n_components_list",
            "--n_components then CLI list then YAML list then default. The scalar setting must still be positive.",
        ),
        Note(
            ("--random_state",),
            "Integer seed from 0 to 4294967295 for fitting and splitting",
            "42",
            _LAST + "Zero is explicit. Seed the 80/20 split, shuffled folds, PCA and random forest.",
            "pca.model.random_state",
            "CLI then YAML then default. A YAML null also selects 42.",
        ),
        Note(
            ("--n_folds",),
            "Integer >= 2",
            "10",
            _LAST
            + "Stratified CV needs at least this many training rows per class and at least two classes."
            " Evaluate only the highest CV F1 projection on the holdout. Ties favor fewer components.",
            "pca.cross_validation.n_folds",
            _ORDER,
        ),
        Note(
            ("--scale_data",),
            _SWITCH,
            "Enabled",
            "Fit StandardScaler separately on each training fold and on the full training partition.",
            scale,
            paired,
        ),
        Note(
            ("--no-scale_data",),
            _SWITCH,
            "Scaling enabled",
            "Skip StandardScaler and scaler export. PCA still centers the predictors.",
            scale,
            paired,
        ),
        Note(
            ("--remove_zero_variance",),
            _SWITCH,
            "Enabled",
            "Drop constant predictors using each fitting partition before scaling. Keep at least one predictor.",
            remove,
            paired,
        ),
        Note(
            ("--no-remove_zero_variance",),
            _SWITCH,
            "Removal enabled",
            "Retain constant numeric predictors in each fit.",
            remove,
            paired,
        ),
    )


def _execution() -> tuple[Note, ...]:
    """Explain worker allocation, estimator jobs, diagnostics and verified output reuse."""
    return (
        Note(
            ("--max_workers",),
            "Integer, parsed but ignored",
            "Automatic pool sizing",
            _LAST + "main passes None regardless of this value. Use --cpu_processes to cap the pool.",
            "None",
            "No configuration override.",
        ),
        Note(
            ("--cpu_processes",),
            "Positive integer for pool execution",
            "1",
            _LAST
            + "Cap the smaller of the retained count list length and CPU count. One component runs sequentially."
            " A nonpositive pool size can trigger sequential fallback.",
            "pca.multiprocessing.cpu_processes",
            _ORDER,
        ),
        Note(
            ("--n_jobs",),
            "Nonzero integer for the random forest, -1 uses all available CPUs",
            "-1 in the main process",
            _LAST
            + "Forked workers inherit the configured global. Freshly spawned workers use -1 for a pool of one"
            " and 1 for larger pools. CV folds run in sequence inside each component job.",
            "pca.multiprocessing.n_jobs",
            _ORDER,
        ),
        Note(
            ("--verbose",),
            _SWITCH,
            "Off",
            "Repeatable. Print additional diagnostics and individual component results.",
            "pca.execution.verbose",
            _ORDER,
        ),
        Note(
            ("--skip_train_if_model_exists",),
            _SWITCH,
            "Off",
            "Repeatable. On the initial attempt require a matching report and verified PCA, classifier and applicable"
            " scaler artifacts for every retained count. Supervised retries use component checkpoints instead.",
            "pca.execution.skip_train_if_model_exists",
            _ORDER,
        ),
    )


def projection_notes() -> tuple[Note, ...]:
    """Return one note per PCA action, including export, checkpoint and shared recovery controls."""
    return (
        *_inputs(),
        *_projection(),
        *_execution(),
        Note(
            ("--caching_enabled",),
            "CLI string or YAML boolean",
            "True",
            _LAST
            + "Only 1, true, yes and y enable it, ignoring case without trimming. Every other string is false."
            " The setting contributes to recovery identity but does not gate model export or component checkpoints.",
            "pca.caching.enabled",
            _ORDER,
        ),
        Note(
            ("--pickle_protocol",),
            "Integer protocol 0 to 5 on Python 3.12",
            "4",
            _LAST
            + "Zero is explicit. Used for PCA pickle and joblib exports even with caching disabled."
            " Component checkpoints always use protocol 4.",
            "pca.caching.pickle_protocol",
            _ORDER,
        ),
        Note(
            ("--results_dir",),
            "Writable directory path",
            "Feature_Analysis/PCA",
            _LAST
            + "Expand ~ and resolve relative paths against the CSV directory. Append Training-v1/"
            "<24-character digest of the CSV filename>/. Models holds fitted artifacts and .oom_recovery holds"
            " supervised checkpoints under this run directory.",
            "pca.export.results_dir",
            _ORDER,
        ),
        Note(
            ("--results_filename",),
            "Nonempty .csv basename without directories, extension case insensitive",
            "PCA_Results.csv",
            _LAST
            + "Write the report in the training directory. Keep its .selection.json receipt."
            " Supervised exports require timestamp in pca.export.results_csv_columns.",
            "pca.export.results_filename",
            _ORDER,
        ),
        *recovery_notes("pca"),
    )


def options(prog: str | None = "pca.py") -> Arguments:
    """Bind PCA declarations to projection and recovery notes. Use the invoked name for None."""
    parser = build_cli_parser(prog)
    return Arguments(parser, snapshot(parser), projection_notes())


def section(arguments: Arguments) -> str:
    """Render PCA options in declaration order and reject changes since capture."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Exit before PCA setup, appending details to native help only when parsing succeeds."""
    arguments = options(None)
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
        raise
    arguments.parser.error("request help with -h or --help")
