"""Describe search configuration without opening datasets or importing estimators."""

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.help_scheduling import scheduling_notes
from Scripts.parser_metadata import snapshot
from utils.hpo_cli import build_cli_parser

_ROOT = "hyperparameters_optimization."
_ORDER = "CLI then YAML then built-in default."


def _inputs() -> tuple[Note, ...]:
    """Explain how the search selects a configuration, runtime title, target and input files."""
    datasets = _ROOT + "datasets and " + _ROOT + "dataset_processing.match_filenames_to_process"
    paths = "CICDDoS2019-Dataset under ./Datasets/CICDDoS2019/01-12/ and ./Datasets/CICDDoS2019/03-11/"
    priority = "Nonblank --csv then nonblank --dataset-path then YAML then built-in directories."
    file_rule = "Last value wins. Expand ~. A file selects its directory and basename. Ignore rules still apply."
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Show usage and exit during argument parsing."),
        Note(
            ("--config",),
            "YAML file path",
            "config.yaml in the working directory",
            "Last value wins. A missing file contributes no settings to the search configuration.",
            "None",
            "Select the file before merging settings. An empty string selects the default.",
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            "Last value wins. Applied before loading settings and resolved again after merging.",
            "process_name, runtime.process_name, execution.process_name or " + _ROOT + "process_name",
            "CLI then first configured value in that order then generated title.",
        ),
        Note(
            ("--target-column",),
            "Nonempty column name",
            "Check the final column against label candidates and fall back to it if none match",
            "Conflicting repetitions fail. Specify the target explicitly if detection is ambiguous.",
            "dataset.target_column",
            _ORDER,
        ),
        Note(("--csv",), "Existing CSV file path", paths, file_rule, datasets, priority),
        Note(
            ("--dataset-path",),
            "Existing directory or CSV file path",
            paths,
            file_rule + " A directory preserves the configured filename filter.",
            datasets,
            priority,
        ),
    )


def _selection() -> tuple[Note, ...]:
    """Distinguish ordered feature strategies and exact classifier names from scheduler aliases."""
    return (
        Note(
            ("--feature-sets",),
            "Comma-separated strategies or YAML list. Also accept extratrees and explicit_features.",
            "full",
            "Last list wins. Normalize case and hyphens to lowercase and underscores. Keep first occurrences."
            " Set hyperparameters_optimization.artifact_paths for custom ga, rfe, pca or extra_trees CSVs."
            " Only missing_feature_policy=error is supported.",
            _ROOT + "feature_sets",
            _ORDER,
        ),
        Note(
            ("--explicit-features",),
            "Ordered JSON array or YAML list of nonblank strings",
            "Empty list",
            "Last list wins. Include explicit in feature_sets to use it. That strategy requires at least one"
            " feature. Names must remain unique after sanitization.",
            _ROOT + "explicit_features",
            _ORDER,
        ),
        Note(
            ("--models",),
            "Comma-separated exact names or YAML list. In addition to the defaults, accept FT-Transformer,"
            " Tabular ResNet, ResNet18, AutoEncoder, LSTM, Extra Trees and Decision Tree.",
            "Random Forest, SVM, XGBoost, Logistic Regression, KNN, Nearest Centroid, Gradient Boosting,"
            " LightGBM, MLP (Neural Net)",
            'Last CLI list wins. Trim names, discard empty entries and duplicates and keep at least one model.'
            ' Use --models "MLP (Neural Net)" with the scheduler alias --trial-workers-by-model mlp=2.',
            _ROOT + "enabled_models",
            _ORDER,
        ),
    )


def _execution() -> tuple[Note, ...]:
    """Include runtime overrides that change effective resource settings after parsing."""

    def setting(flag: str, values: str, default: str, behavior: str) -> Note:
        """Map the first spelling to its execution key."""
        return Note(
            (flag,),
            values,
            default,
            "Last value wins. " + behavior,
            _ROOT + "execution." + flag[2:].replace("-", "_"),
            _ORDER,
        )

    return (
        setting(
            "--n-jobs",
            "Nonzero integer",
            "-2",
            "Positive counts are capped at available CPUs. -1 uses all and -2 reserves one."
            " Each further decrement reserves another, leaving at least one. Managed search sets n_jobs to one.",
        ),
        setting(
            "--sample-fraction",
            "Float greater than zero and at most one",
            "null (full training split)",
            "Fractions below one select a stratified training sample. Each class needs ten sampled rows for CV.",
        ),
        setting(
            "--svm-max-iter",
            "Integer, -1 or a nonnegative iteration count",
            "-1",
            "Use -1 for unlimited SVC iterations. Substituted LinearSVC uses 10000 for a negative setting.",
        ),
    )


def _switches() -> tuple[Note, ...]:
    """Describe both polarities with one effective default and destination per preference."""
    pairs = (
        ("verbose", "false", "Enabling verbose output forces low-memory CSV reads."),
        ("low-memory", "false", "Controls pandas CSV parsing. Verbose mode forces true even after --no-low-memory."),
        (
            "skip-train-if-model-exists",
            "false",
            "Reuse requires verified exports. Restart attempts also request reuse. Trial recovery is separate.",
        ),
        (
            "use-linear-svc-for-linear-kernel",
            "false",
            "Substitute LinearSVC only for linear SVM trials. Changing this setting can change results.",
        ),
        (
            "enable-parallel-for-non-n-jobs-classifiers",
            "true",
            (
                "Allow parallel trials for SVM, Nearest Centroid, Gradient Boosting and MLP."
                " Managed scheduling disables this path. ThunderSVM is excluded."
            ),
        ),
    )
    notes = []
    for key, default, behavior in pairs:
        negative = key.replace("enable-", "disable-") if key.startswith("enable-") else "no-" + key
        for flag in (key, negative):
            notes.append(
                Note(
                    ("--" + flag,),
                    "Switch, YAML boolean",
                    default,
                    "Last switch wins. " + behavior,
                    _ROOT + "execution." + key.replace("-", "_"),
                    _ORDER,
                )
            )
    return tuple(notes)


def _exports() -> tuple[Note, ...]:
    """Describe relative locations for the versioned cache, models and results table."""
    fields = (
        (
            "results-dir",
            "Nonblank directory path",
            "Hyperparameter_Optimization",
            "Relative paths start at the input CSV directory.",
        ),
        (
            "results-filename",
            "Filename ending in .csv",
            "Hyperparameter_Optimization_Results.csv",
            "Use a filename within the results directory.",
        ),
        (
            "model-export-base-dir",
            "Directory path",
            "Hyperparameter_Optimization/Models",
            "Relative paths start at the input CSV directory. Models go under HPO_v1.",
        ),
        (
            "cache-prefix",
            "Directory name prefix string",
            "Cache_",
            "Prefix HPO_v1 beside the results table. Changing the prefix selects a different cache.",
        ),
    )
    return tuple(
        Note(
            ("--" + flag,),
            values,
            default,
            "Last value wins. " + behavior,
            _ROOT + "export." + flag.replace("-", "_"),
            "Nonempty CLI value then YAML then built-in default.",
        )
        for flag, values, default, behavior in fields
    )


def search_notes() -> tuple[Note, ...]:
    """Cover every search action once, sharing scheduling, recovery and provenance semantics."""
    return (
        *_inputs(),
        *_selection(),
        *_execution(),
        *_switches(),
        *_exports(),
        *scheduling_notes(),
        *recovery_notes("hyperparameters_optimization"),
    )


def options(prog: str = "hyperparameters_optimization.py") -> Arguments:
    """Pair a fresh search parser with the offline notes for discovery."""
    cli = build_cli_parser(prog)
    return Arguments(cli, snapshot(cli), search_notes())


def section(arguments: Arguments) -> str:
    """Render the reviewed details for both native and Make discovery."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help() -> None:
    """Append details only when argparse has printed native help and exited successfully."""
    arguments = options()
    try:
        arguments.parser.parse_args()
    except SystemExit as result:
        if result.code == 0:
            print("\nArgument details")
            print(section(arguments))
        raise
