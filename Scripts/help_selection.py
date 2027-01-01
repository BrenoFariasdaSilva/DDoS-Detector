"""Describe the Extra Trees Make recipe without loading data or starting the selector."""

from dataclasses import replace

from Scripts.help_evaluation import experiment
from Scripts.help_extratrees import options
from Scripts.help_pages import Operation


def selection() -> Operation:
    """Pair the shared experiment launcher with the selector's training, recovery and logging behavior."""
    page = experiment(
        "extratrees",
        purpose=(
            "Rank numeric features by Extra Trees importance for downstream stacking. Fit on the training partition "
            "and evaluate the fitted forest on a separate stratified holdout."
        ),
        presets=(
            "No injected options, subcommands or positional inputs. Use the full names from "
            "utils.extratrees_cli.build_cli_parser. Use --combined-files only with a directory."
        ),
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. "
            "In the worker, extra_trees.execution and extra_trees.dataset override matching root keys. "
            "execution.low_memory controls CSV parsing (false). dataset.test_size sets the holdout fraction "
            "(0.2, strictly between 0 and 1). dataset.remove_zero_variance defaults to true. "
            "extra_trees.model.criterion defaults to gini and extra_trees.model.max_features to sqrt. "
            "telegram.enabled and telegram.verify_env default to true. With verification off, complete environment "
            "credentials can replace the repository .env file."
        ),
        inputs=(
            "Supply a labeled CSV or a directory of distinct CSVs with common columns. "
            "Rows with missing, infinite or out-of-range numeric values are dropped. Keep at least two target "
            "classes with enough examples for stratification and eligible numeric predictors after filtering."
        ),
        outputs=(
            "Training-v1 holds the ranked CSV and its .selection.json receipt. Supervised runs also write "
            "an .oom-complete.json record. An automatic retry can reuse a verified completed result, including "
            "a matching legacy result when the training CSV is absent and no target column was configured. "
            "Interrupted fitting restarts from the beginning."
        ),
        effects=(
            "Creates log and output directories, clears the terminal and may prepare Linux services, send Telegram "
            "notifications, record provenance and restart after OOM. Allow memory for all combined rows. "
            "Writers to the same result wait for its lock. Detached startup does not confirm completion."
        ),
        errors=(
            "Check header uniqueness, target agreement, class sizes and output permissions. "
            "If existing selection evidence is incompatible, choose a separate --results-dir. "
            "Keep the CSV and receipt together and never remove an active lock."
        ),
        examples=(
            "make extratrees",
            """make extratrees ARGS='--dataset-path "data set/sample.csv" --target-column Class'""",
            "make extratrees ARGS='--combined-files --dataset-path data --n-features-to-select 10 --cv-folds 5'",
            "make extratrees DETACH=1 LOG_FILE=selection-launch.log ARGS=--config=selection.yaml",
        ),
        arguments=options(),
    )
    return replace(
        page,
        logs=(
            "The worker appends to paths.logs_dir/extratrees.log (default ./Logs/extratrees.log). "
            "An initial unsupervised launch clears it first if logging.clean is true (default). "
            "Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and extratrees.log). "
            "Choose a distinct LOG_FILE to separate streams. Make log settings do not relocate the worker log."
        ),
    )
