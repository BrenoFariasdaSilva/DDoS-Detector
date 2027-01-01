"""Describe Extra Trees options without loading datasets, worker modules or configuration."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.parser_metadata import snapshot
from utils.extratrees_cli import build_cli_parser

_LAST = "Last value wins. "
_SWITCH = "Switch, YAML boolean"
_ORDER = "Explicit CLI then YAML then built-in default."
_SCOPED = "Explicit CLI then extra_trees scope then root YAML then built-in default."


def _inputs() -> tuple[Note, ...]:
    """Explain worker discovery, naming and shared dataset settings."""
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Show usage and exit during parsing."),
        Note(
            ("--config",),
            "Path to a YAML mapping",
            "Working directory config.yaml then config.yaml.example then built-in settings",
            _LAST
            + "The worker expands ~ but the supervisor does not. An existing file without a .yaml or .yml"
            " suffix (case insensitive), including config.yaml.example, disables OOM supervision.",
            "None",
            "A nonempty path replaces discovery. The worker rejects missing files.",
        ),
        Note(
            ("--target-column",),
            "Exact nonblank column name shared by every input",
            "Last column subject to dataset.label_candidates and ambiguity checks",
            _LAST + "Quote spaces. Resolve ambiguous labels before preprocessing.",
            "extra_trees.dataset.target_column or dataset.target_column",
            _SCOPED,
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            _LAST + "Apply after parsing and resolve again after merging configuration.",
            "process_name, runtime.process_name, extra_trees.execution.process_name, execution.process_name,"
            " extra_trees.process_name or extratrees.process_name",
            "CLI then first configured name in that order then generated title.",
        ),
        Note(
            ("--dataset-path",),
            "Readable CSV path or directory in combined mode",
            "./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv",
            _LAST + "Both spellings accept ~ and paths relative to the working directory. Quote spaces.",
            "extra_trees.execution.dataset_path or execution.dataset_path",
            _SCOPED,
        ),
        Note(
            ("--combined-files",),
            _SWITCH,
            "Off",
            "Repeatable. Combine common columns of direct *.csv files in memory, largest files first."
            " Requires at least one CSV and agreement on the target.",
            "extra_trees.execution.combined_files or execution.combined_files",
            _SCOPED,
        ),
        Note(
            ("--verbose",),
            _SWITCH,
            "Off",
            "Repeatable. Sets the flag but the selector logs progress regardless of this value.",
            "extra_trees.execution.verbose or execution.verbose",
            _SCOPED,
        ),
    )


def selector_notes() -> tuple[Note, ...]:
    """Return one note per selector action, including recovery and training export controls."""
    jobs = _LAST + "Use -1 for all available CPUs or -2 for all but one, with at least one job."
    model = "extra_trees.model."
    return (
        *_inputs(),
        *recovery_notes("extra_trees"),
        Note(
            ("--n-features-to-select",),
            "Positive integer",
            "20",
            _LAST + "Mark the highest importances up to the eligible predictor count. Export the full ranking.",
            "extra_trees.selection.n_features_to_select",
            _ORDER,
        ),
        Note(
            ("--n-estimators",), "Positive integer", "200", _LAST + "Trees per forest.", model + "n_estimators", _ORDER
        ),
        Note(
            ("--random-state",),
            "Integer seed from 0 to 4294967295 for fitting and splitting",
            "42 for both seeds",
            _LAST + "Zero is explicit. The dataset seed controls the stratified split and shuffled CV folds.",
            "extra_trees.dataset.random_state or dataset.random_state, plus extra_trees.model.random_state",
            "CLI sets both. Otherwise resolve the model independently and prefer scoped dataset YAML over root.",
        ),
        Note(("--n-jobs",), "Nonzero integer", "1", jobs, model + "n_jobs", _ORDER),
        Note(
            ("--cv-folds",),
            "Positive integer even when disabled",
            "10",
            _LAST + "Cap at the smallest training class size. Skip diagnostics below two effective folds.",
            "extra_trees.cross_validation.n_folds",
            _ORDER,
        ),
        Note(
            ("--disable-cv",),
            _SWITCH,
            "CV enabled",
            "Repeatable. Set enabled to false. Final fitting and holdout evaluation still run.",
            "extra_trees.cross_validation.enabled",
            _ORDER,
        ),
        Note(
            ("--results-dir",),
            "Directory path",
            "Feature_Analysis/Extra_Trees",
            _LAST
            + "Both spellings expand ~. Resolve relative paths against the CSV parent or combined input directory."
            " Append Training-v1/<24-character digest of the input basename>/.",
            "extra_trees.export.results_dir",
            _ORDER,
        ),
        Note(
            ("--results-filename",),
            "CSV filename ending in .csv (case insensitive)",
            "Extra_Trees_Results.csv",
            _LAST + "Use a basename. The resolved parent must equal the results root before adding Training-v1.",
            "extra_trees.export.results_filename",
            _ORDER,
        ),
        Note(
            ("--results-csv-columns",),
            "Comma-separated names on CLI or YAML list of nonblank names",
            "timestamp, tool, run_index, model, dataset, dataset_path, hyperparameters, cv_method, train_test_split,"
            " scaling, cv_accuracy, cv_precision, cv_recall, cv_f1_score, cv_fpr, cv_fnr, test_accuracy,"
            " test_precision, test_recall, test_f1_score, test_fpr, test_fnr, feature_extraction_time_s,"
            " training_time_s, testing_time_s, elapsed_run_time, hardware, best_features, union_features_across_runs,"
            " rfe_ranking, feature_name, original_feature_index, extra_trees_importance, importance_rank, selected,"
            " configured_selected_feature_count, actual_selected_feature_count, n_estimators, random_state, n_jobs,"
            " n_train, n_test, source_feature_count, eligible_feature_count, target_column, excluded_columns",
            _LAST
            + "Trim CLI names and drop empty entries. Include feature_name, extra_trees_importance,"
            " importance_rank and selected. Insert missing hardware after elapsed_time_s"
            " or append it if absent. Duplicate hardware aliases fail.",
            "extra_trees.export.results_csv_columns",
            _ORDER,
        ),
    )


def options(prog: str | None = "extratrees.py") -> Arguments:
    """Pair the Extra Trees parser with selection and recovery notes. Use the invoked name for None."""
    parser = build_cli_parser(prog)
    return Arguments(parser, snapshot(parser), selector_notes())


def section(arguments: Arguments) -> str:
    """Render selector settings in parser order and reject disagreement with the captured arguments."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Exit before selector setup, adding option details only when argparse exits successfully."""
    arguments = options(None)
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
        raise
    arguments.parser.error("request help with -h or --help")
