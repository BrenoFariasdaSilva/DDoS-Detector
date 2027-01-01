"""Describe RFE selection, export and recovery settings without importing the training worker."""

from Scripts.help_arguments import Note
from Scripts.help_recovery import recovery_notes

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
