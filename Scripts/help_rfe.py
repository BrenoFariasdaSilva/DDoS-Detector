"""Describe RFE selection, export and recovery settings without importing the training worker."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.parser_metadata import snapshot
from utils.rfe_cli import build_cli_parser

_LAST = "Last value wins. "
_ORDER = "Explicit CLI then YAML then built-in default."
_SWITCH = "Switch, YAML boolean"


def _inputs() -> tuple[Note, ...]:
    """Explain RFE configuration discovery, process naming and the raw classification schema."""
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Display usage and exit during parsing."),
        Note(
            ("--config",),
            "Path to a YAML mapping",
            "Worker and provenance look beside rfe.py for config.yaml then config.yaml.example, then use defaults",
            _LAST
            + "Resolve relative paths from the working directory. The supervisor checks only config.yaml there"
            " by default. An existing explicit file outside .yaml or .yml (case insensitive) disables OOM supervision.",
            "None",
            "A nonempty path replaces discovery. A missing file leaves worker defaults. Without an rfe section,"
            " the worker treats the whole mapping as rfe. Keep dataset and recovery keys at their documented paths."
            " Only rfe and selected dataset keys reach the merged configuration. Worker Telegram setup therefore"
            " defaults to enabled with .env verification even when root telegram settings say otherwise.",
            "Choose the configuration file for recursive feature elimination.",
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            _LAST + "Requires setproctitle. Parsing applies the title and removes it from the CLI settings.",
            "rfe.process_name",
            "After merging, the worker replaces the CLI title with the configured name or a generated title."
            " Root process_name is discarded when an rfe section exists.",
        ),
        Note(
            ("--dataset_path",),
            "Readable labeled CSV path with unique headers and numeric predictors",
            "Unset. config.yaml.example supplies ./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv",
            _LAST + "Supply a path by CLI or YAML. Quote spaces. Relative paths use the working directory.",
            "rfe.execution.dataset_path",
            _ORDER,
            "Select the input CSV for training and holdout evaluation.",
        ),
        Note(
            ("--target-column",),
            "Exact nonblank raw column name",
            "Final column subject to dataset.label_candidates and ambiguity checks",
            _LAST + "Quote spaces. Keep at least two classes in the training partition after cleaning.",
            "dataset.target_column",
            _ORDER,
        ),
    )


def _selection() -> tuple[Note, ...]:
    """Distinguish per-fold elimination settings from final RFE feature counts and holdout evaluation."""
    return (
        Note(
            ("--n_features_to_select",),
            "Positive integer or YAML null for all eligible predictors",
            "10",
            _LAST
            + "Cap each fit at its number of varying numeric predictors. With CV, keep features supported by"
            " a strict majority of folds. Only if none qualify, use mean rank to choose up to the requested count.",
            "rfe.selection.n_features_to_select",
            _ORDER,
            "Set the selection count per fit. The final count can differ.",
        ),
        Note(
            ("--step",),
            "Positive integer",
            "1",
            _LAST + "Stop at the selection count. A single remaining predictor needs no elimination.",
            "rfe.selection.step",
            _ORDER,
            "Remove up to this many low-ranked predictors per elimination round.",
        ),
        Note(
            ("--estimator",),
            "String containing random (case insensitive)",
            "random_forest",
            _LAST + "Empty string or YAML null also selects random_forest. Other names fail at selection.",
            "rfe.model.estimator",
            _ORDER,
            "Use a 100-tree random forest for selection, fold evaluation and the final classifier.",
        ),
        Note(
            ("--random_state",),
            "Integer from 0 to 4294967295",
            "42",
            _LAST + "Zero is explicit. Stratify the 80/20 split when feasible, otherwise split without stratification.",
            "rfe.model.random_state",
            _ORDER,
            "Seed the holdout split, shuffled training folds and random forests.",
        ),
        Note(
            ("--n_folds",),
            "Integer >= 2",
            "10",
            _LAST
            + "Cap folds at the smallest training class size. If it is one, select once on the training partition"
            " without CV. Evaluate the final classifier on the reserved holdout.",
            "rfe.cross_validation.n_folds",
            _ORDER,
            "Limit the number of stratified training folds.",
        ),
    )


def _execution() -> tuple[Note, ...]:
    """Describe RFE parallelism, diagnostic logging and the separate controls for reuse and serialization."""
    return (
        Note(
            ("--n_jobs",),
            "Nonzero integer for fitting, -1 uses all available CPUs",
            "-1",
            _LAST + "Configuration accepts zero but forest fitting rejects it. RFE processes folds sequentially.",
            "rfe.multiprocessing.n_jobs",
            _ORDER,
            "Set parallel jobs inside each random forest.",
        ),
        Note(
            ("--cpu_processes",),
            "Positive integer",
            "1",
            _LAST + "Validated and included in recovery identity. It does not create a process pool.",
            "rfe.multiprocessing.cpu_processes",
            _ORDER,
            "Record the CPU process setting without changing RFE parallelism.",
        ),
        Note(
            ("--caching_enabled",),
            "CLI string or YAML boolean",
            "True",
            _LAST
            + "Only 1, true, yes and y enable it, ignoring case without trimming. All other strings are false."
            " Disabling it does not stop model exports, reuse checks or supervised fold checkpoints.",
            "rfe.caching.enabled",
            _ORDER,
            "Set the caching value included in recovery identity.",
        ),
        Note(
            ("--pickle_protocol",),
            "Integer from 0 to 5",
            "4",
            _LAST + "Zero is explicit. Joblib exports use their own default and fold checkpoints use JSON.",
            "rfe.caching.pickle_protocol",
            _ORDER,
            "Record a protocol in recovery settings without changing serialization.",
        ),
        Note(
            ("--verbose",),
            _SWITCH,
            "Off",
            "Repeatable. The worker logs to ./Logs/rfe.log even when quiet. An initial unsupervised launch"
            " truncates it. Supervised launches and retries append.",
            "rfe.execution.verbose",
            "The switch enables diagnostics. Omit it to retain YAML or the default.",
            "Print extra diagnostics, including CV metrics and feature ranks.",
        ),
        Note(
            ("--skip_train_if_model_exists",),
            _SWITCH,
            "Off",
            "Repeatable. Selection still runs. Check the newest matching model by modification time."
            " Missing models trigger training. Conflicting selection evidence or selected features fail."
            " Supervised retries only reuse verified bundles from the same recovery identity.",
            "rfe.execution.skip_train_if_model_exists",
            "The switch requests reuse. Omit it to retain YAML or the default.",
            "Try to reuse the final classifier, scaler, feature list and parameters.",
        ),
    )


def elimination_notes() -> tuple[Note, ...]:
    """Cover every RFE action, including training-specific output locations and shared supervisor policies."""
    return (
        *_inputs(),
        *_selection(),
        *_execution(),
        Note(
            ("--results_dir",),
            "Nonempty writable directory path",
            "Feature_Analysis/RFE",
            _LAST
            + "Resolve relative paths under the CSV directory. Use an absolute path instead of a literal ~."
            " Append Training-v1/<24-character digest of the CSV filename>/. Models holds the fitted bundle."
            " Supervised runs store fold checkpoints under .oom_recovery. Retries verify the input, script,"
            " settings, selection and supervising run. Use a separate directory for incompatible reports.",
            "rfe.export.results_dir",
            _ORDER,
        ),
        Note(
            ("--results_filename",),
            "Nonempty .csv basename without directories, extension case insensitive",
            "RFE_Results.csv",
            _LAST
            + "Merge compatible report rows and attempt a PNG table. Keep .selection.json receipts."
            " Supervised runs require timestamp in the nonempty rfe.export.results_csv_columns list.",
            "rfe.export.results_filename",
            _ORDER,
        ),
        *recovery_notes("rfe"),
    )


def options(prog: str | None = "rfe.py") -> Arguments:
    """Capture the RFE parser and elimination notes using the invoked program name when prog is None."""
    parser = build_cli_parser(prog)
    return Arguments(parser, snapshot(parser), elimination_notes())


def section(arguments: Arguments) -> str:
    """Check the captured RFE declarations before rendering their argument details."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Exit before RFE startup with native parser diagnostics or help followed by elimination details."""
    arguments = options(None)
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
        raise
    arguments.parser.error("request help with -h or --help")
