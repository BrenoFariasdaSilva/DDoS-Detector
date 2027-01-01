"""Describe PCA arguments independently of the worker, fitted models and live configuration."""

from Scripts.help_arguments import Note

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
