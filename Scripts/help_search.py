"""Describe search configuration without opening datasets or importing estimators."""

from Scripts.help_arguments import Note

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
