"""Describe selection, projection and elimination recipes without loading data or starting workers."""

from dataclasses import replace

from Scripts.help_evaluation import experiment
from Scripts.help_extratrees import options
from Scripts.help_pages import Operation
from Scripts.help_pca import options as projection_options
from Scripts.help_rfe import options as elimination_options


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
    return _worker_logs(page)


def _worker_logs(page: Operation) -> Operation:
    """Describe conditional cleanup and distinguish detached output from each worker's own file."""
    return replace(
        page,
        logs=(
            f"The worker appends to paths.logs_dir/{page.target}.log (default ./Logs/{page.target}.log). "
            "An initial unsupervised launch clears it first if logging.clean is true (default). "
            f"Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and {page.target}.log). "
            "Choose a distinct LOG_FILE to separate streams. Make log settings do not relocate the worker log."
        ),
    )


def projection() -> Operation:
    """Connect the PCA launcher to its reviewed options, model selection and component recovery rules."""
    page = experiment(
        "pca",
        purpose=(
            "Compare PCA component counts using training folds. Select by mean weighted F1 across folds, "
            "then evaluate only the winner on the 20 percent holdout."
        ),
        presets=(
            "No injected arguments, subcommands or positional inputs. Use the spellings from"
            " utils.pca_cli.build_cli_parser. The evaluator is a 100-tree random forest regardless of"
            " pca.model.estimator."
        ),
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. "
            "The option defaults below are built in. config.yaml.example supplies pca.execution.dataset_path and "
            "sets pca.dimensionality.n_components_list to 8, 16, 24, 32, 48, 64, 128. "
            "Root execution.play_sound defaults to false. telegram.enabled and telegram.verify_env default to true. "
            "With verification off, complete environment credentials can replace the repository .env file."
        ),
        inputs=(
            "Provide one labeled CSV with unique headers and numeric predictors. Retain at least two classes "
            "and enough rows per class for the stratified split and requested training folds."
        ),
        outputs=(
            "Training-v1 stores a CSV report with a .selection.json receipt and attempts a PNG table. "
            "Models contains PCA pickles, fitted classifiers and optional scalers with matching receipts. "
            "Keep these together. Supervised retries can reuse verified component checkpoints from .oom_recovery "
            "when the input, settings, code identity and supervising run match."
        ),
        effects=(
            "Creates log and output directories, clears the terminal and checks table rendering, which may install "
            "Chromium. Can prepare Linux services, start worker processes, record provenance, send Telegram messages, "
            "restart after OOM and play a sound on exit. Detached startup does not confirm completion."
        ),
        errors=(
            "Check the CSV path, target, class counts, component limits and available memory. "
            "Use a separate --results_dir for incompatible selection evidence. Never edit live checkpoints."
        ),
        examples=(
            """make pca ARGS='--dataset_path "data set/sample.csv" --target-column Class --n_components 2'""",
            "make pca ARGS='--config projection.yaml --n_components_list 2,4,8 --n_jobs -1 --no-scale_data'",
            "make pca DETACH=1 LOG_FILE=projection-launch.log ARGS=--config=projection.yaml",
        ),
        arguments=projection_options(),
    )
    return _worker_logs(page)


def elimination() -> Operation:
    """Describe the RFE launch, training-only feature selection, verified retries and fixed log location."""
    page = experiment(
        "rfe",
        purpose=(
            "Select predictors by recursive feature elimination. Fit scaling and selection on training data only. "
            "Evaluate the final random forest on the 20 percent holdout."
        ),
        presets=(
            "No injected options, subcommands or positional inputs. Use the full spellings from "
            "utils.rfe_cli.build_cli_parser. The feature count applies per fit."
        ),
        yaml=(
            "Linux service preparation and provider selection consult repository config.yaml independently of "
            "--config. The supervisor reads recovery settings before the worker merges rfe and dataset settings. "
            "Root telegram.enabled can affect service setup. The worker still defaults to checking the repository "
            ".env file. Neither logging.clean nor paths.logs_dir controls the RFE worker log."
        ),
        inputs=(
            "Supply one labeled CSV with unique headers, numeric predictors and at least two training classes "
            "after cleaning and splitting. Each fit needs a varying predictor."
        ),
        outputs=(
            "Training-v1 holds the CSV report, .selection.json receipts and optional PNG table. Models contains "
            "the classifier, scaler, selected features and parameters. CV can also write .rfe_folds_meta.json "
            "dashboard records. Supervised retries can reuse verified folds and the matching final model bundle."
        ),
        effects=(
            "Creates log and output directories, clears the terminal and checks table rendering, which may install "
            "Chromium. Can prepare Linux services, send Telegram messages, record provenance and restart after OOM. "
            "Successful runs can play a sound on exit outside Windows regardless of execution.play_sound. "
            "Detached startup does not confirm completion."
        ),
        errors=(
            "Check target spelling, class counts, selection settings, output permissions and available memory. "
            "Keep receipts with their artifacts and never edit active checkpoints. Inspect detached logs for failures."
        ),
        examples=(
            """make rfe ARGS='--dataset_path "data set/sample.csv" --target-column Class --n_features_to_select 5'""",
            "make rfe ARGS='--config elimination.yaml --step 2 --n_folds 5 --n_jobs -1'",
            "make rfe DETACH=1 LOG_FILE=elimination-launch.log ARGS=--config=elimination.yaml",
        ),
        arguments=elimination_options(),
    )
    return replace(
        page,
        logs=(
            "The worker clears ./Logs/rfe.log on the initial unsupervised attempt and appends otherwise. "
            "Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and rfe.log). "
            "Choose a distinct LOG_FILE to separate streams. Make log settings do not relocate the worker log."
        ),
    )
