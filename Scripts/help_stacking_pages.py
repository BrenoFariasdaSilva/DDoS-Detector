"""Describe the two Make launches of stacking.py without reading settings or importing the worker."""

from dataclasses import replace

from Scripts.help_evaluation import experiment
from Scripts.help_pages import Operation
from Scripts.help_stacking import display_options


def _page(target: str, purpose: str, presets: str, example: str) -> Operation:
    """Keep both recipes on the stacking.py launcher and log paths while labeling each invocation separately."""
    page = experiment(
        "stacking",
        purpose=purpose,
        presets=presets,
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. The worker reads"
            " --config or config.yaml beside stacking.py over built-in defaults. With defaults, all stacking.methods"
            " are enabled, stacking.combined_files_evaluation is true and both formats are csv. The combined grid"
            " can lead to AutoML even though automl.enabled defaults to false. automl sets search budgets."
            " evaluation controls parallelism and run selection. Neither recipe sets explainability.enabled"
            " (true) or evaluation.experiment_run_workers (no selected IDs). memory_watcher.enabled defaults to false."
        ),
        inputs=(
            "Provide labeled data via --dataset-path or configured datasets. Combined files need common numeric"
            " predictors. Supply compatible feature selections, tuned parameters and synthetic samples for the"
            " corresponding comparisons. --allow-generator-holdout is a CLI switch, default off, with no value."
            " Requires compatibility provenance. Accept legacy generators trained on the original CSV for"
            " exploratory use. Scores may be optimistic. Repeat the switch on resume. See docs/augmentation.md."
        ),
        outputs=(
            "Look under stacking.results_dir (Stacking within the dataset directory) for run-specific CSV results"
            " and caches. Model retention, AutoML and explanation settings affect additional artifacts."
            " With generator holdout consent, results and caches use a GeneratorHoldout subdirectory."
        ),
        effects=(
            "Creates the log directory, clears the terminal and can prepare Linux services, send Telegram messages,"
            " record provenance, spawn processes and restart after OOM. Training can use substantial CPU, RAM and"
            " disk. Cache maintenance can delete models when explicitly requested. Detached launch does not"
            " confirm completion."
        ),
        errors=(
            "Check the dataset path, formats, target headers, artifact provenance and available memory."
            " For missing methods inspect isolation switches, combination filters and cache hits."
            " Do not modify active caches or remove locks. Inspect detached logs for later failures."
        ),
        examples=(
            f"make {target}",
            f"""make {target} ARGS='--dataset-path "data set/training" --target-column Label --n-jobs -1'""",
            f"make {target} {example}",
            f"""make {target} ARGS='--dataset-path "Datasets/Example" --enable-augmentation --test-augmentation"""
            " --allow-generator-holdout'",
            f"make {target} DETACH=1 LOG_FILE=training-launch.log ARGS=--config=training.yaml",
        ),
        arguments=display_options(),
    )
    return replace(
        page,
        target=target,
        precedence=(
            "Use the full options from utils.stacking.cli_config.build_cli_parser in ARGS. No positional inputs or"
            " subcommands. CLI generally overrides YAML. The last method toggle wins, but --stacking-only or"
            " --automl-only overrides ordinary method choices even when isolation comes from YAML."
            " See each option for exceptions and preflight checks."
        ),
        logs=(
            "Training logs to paths.logs_dir (./Logs) using stacking.log, stacking_only.log or automl_only.log"
            " according to mode. With logging.clean true (default), the worker clears its log before appending"
            " unless supervised or replaying at boot. Unix detached output appends to LOG_DIR/LOG_FILE"
            " (defaults ./Logs and stacking.log for both targets). Choose a distinct LOG_FILE to separate streams."
            " Make log variables do not relocate worker logs."
        ),
    )


def stacking() -> Operation:
    """Explain the unmodified argument list and the worker's augmented-test override on omission."""
    return _page(
        "stacking",
        "Evaluate classifiers with configured methods and optional ensemble and AutoML searches.",
        "No injected flags. Pass only ARGS to stacking.py. Omission of --test-augmentation replaces"
        " execution.test_data_augmentation with false even when YAML enables it. Use stacking-full for"
        " a verbose combined comparison with the regular ensemble and AutoML disabled by preset.",
        "ARGS='--separate-files --feature-sets full,pca --disable-automl'",
    )


def stacking_full() -> Operation:
    """List the full recipe's exact prefix and show how trailing flags can restore both disabled methods."""
    return _page(
        "stacking-full",
        "Compare individual classifiers on combined data with augmentation testing and memory monitoring.",
        "Before ARGS, stacking.py receives --verbose --combined-files --disable-stacking --enable-augmentation"
        " --test-augmentation --enable-feature-selection --enable-hyperparameters --disable-automl"
        " --dataset-file-format=csv --augmentation-file-format=csv --enable-memory-watcher."
        " This disables both the regular StackingClassifier and AutoML. Append --enable-stacking --enable-automl"
        " to restore both. Later format and watcher flags replace the preset. --both takes priority over"
        " --separate-files and --combined-files. There is no inverse for --verbose. Use stacking for no preset.",
        "ARGS='--enable-stacking --enable-automl --no-test-augmentation --disable-memory-watcher'",
    )
