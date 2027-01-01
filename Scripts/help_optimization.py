"""Describe the Make optimization recipe without importing the search runtime."""

from Scripts.help_evaluation import experiment
from Scripts.help_pages import Operation
from Scripts.help_search import options


def optimization() -> Operation:
    """Bind search configuration, trial scheduling and output ownership to the public command."""
    return experiment(
        "hyperparameters_optimization",
        purpose=(
            "Tune classifiers with resumable trials. Compare parameter combinations by mean weighted F1 "
            "over ten stratified folds on training data. Keep the outer test split out of selection."
        ),
        presets=(
            "No injected options, subcommands or positional inputs. Use full flag names. "
            "Repeat --trial-workers-by-model MODEL=COUNT once per enabled classifier to limit managed trials. "
            "--adaptive-trials refills available slots during a batch. Use --no-adaptive-trials for fixed batches. "
            "CPU and memory limits can reduce grants. Parallel fits use one job each."
        ),
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. "
            "Provider selection checks telegram.enabled. In the chosen file telegram.enabled and telegram.verify_env "
            "default to true. Service setup failures can suppress delivery. "
            "Under hyperparameters_optimization, search_grids maps exact model names to parameter grids "
            "(default empty, use built-in grids). classifier_performance supplies model-specific settings over "
            "stacking defaults for KNN, Random Forest and Gradient Boosting. Search owns its scheduler."
        ),
        inputs=(
            "Use labeled CSVs with numeric predictors. Process files separately. "
            "Under hyperparameters_optimization.dataset_processing, match_filenames_to_process defaults to all, "
            "ignore_files excludes Hyperparameter_Optimization_Results.csv by default and ignore_dirs defaults to "
            "Classifiers_Hyperparameters, Dataset_Description, Data_Separability and Feature_Analysis. "
            "Provide the selected feature artifacts and enough rows for stratified sampling."
        ),
        outputs=(
            "Each CSV directory anchors relative export paths. The results table and selection receipts accompany "
            "trial caches and exported model pipelines. Unchanged studies resume validated trials. "
            "Stop the previous writer first. Changing the feature representation or grid can start a new study."
        ),
        effects=(
            "Creates the log directory, clears the terminal and may provision Linux services, send Telegram "
            "messages, play a sound and restart after confirmed OOM. Boot recovery requires an eligible Linux "
            "launch and matching source. Trials can consume substantial memory, CPU and disk. "
            "Detached launch success does not establish search completion."
        ),
        errors=(
            "Check label selection, missing feature artifacts, class counts, unavailable classifiers, conflicting "
            "model aliases and output locks. Inspect logs before retrying. Keep active runs on their original code."
        ),
        examples=(
            "make hyperparameters_optimization",
            """make hyperparameters_optimization ARGS='--csv "data set/sample.csv" --models "Decision Tree"'""",
            (
                "make hyperparameters_optimization ARGS='--config hpo.yaml --csv tiny.csv --classifier-workers 2 "
                "--trial-workers-by-model logistic_regression=4 --trial-workers-by-model mlp=2'"
            ),
            "make hyperparameters_optimization DETACH=1 LOG_FILE=search-launch.log ARGS=--config=study.yaml",
        ),
        arguments=options(),
    )
