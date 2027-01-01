"""Describe the Make feature search recipe without loading experimental dependencies."""

from Scripts.help_evaluation import experiment
from Scripts.help_ga import options
from Scripts.help_pages import Operation


def feature_search() -> Operation:
    """Bind the feature selection launcher to its parser, training boundaries and recovery rules."""
    return experiment(
        "genetic_algorithm",
        purpose=(
            "Select features for one CSV. Compare binary feature masks using random forests, weighted F1 and "
            "feature count. Keep the outer holdout separate from selection."
        ),
        presets=(
            "No injected options, subcommands or positional inputs. Use the full option names from "
            "utils.ga_cli.build_cli_parser. For a single population size set --min-pop and --max-pop equally. "
            "Keep --n-jobs 1 with --ga-performance-candidate and specify a positive --hybrid-cpu-budget."
        ),
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. "
            "In the worker, paths.logs_dir sets the application log directory (default ./Logs). "
            "telegram.enabled defaults to true. dataset.remove_zero_variance defaults to true. "
            "Under genetic_algorithm, progress.state_dir_name defaults to ga_progress and must stay inside the "
            "training output directory. caching.enabled defaults to true. The fitness database requires both "
            "caching and execution.resume_progress. Checkpoints are saved each generation during resumable runs. "
            "The legacy execution.progress_save_interval does not change that cadence."
        ),
        inputs=(
            "Supply one labeled CSV with numeric predictors and at least two classes. Allow enough examples of "
            "each class for a stratified split. Use --target-column for ambiguous labels. The default input is "
            "./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv."
        ),
        outputs=(
            "The results root contains a Training-v1 directory partitioned by input filename digest. "
            "Expect results CSV, model artifacts, plots and progress files. Resume only with compatible source, "
            "data, settings and paths. Keep the previous writer stopped. Legacy migrations are rejected."
        ),
        effects=(
            "Creates the log directory, clears the terminal and may prepare Linux services, send Telegram messages, "
            "play a sound and start resource monitoring and parallel workers. Allow CPU, memory and disk space. "
            "OOM supervision requires resume and excludes existing .env files selected as configuration. "
            "Boot recovery requires an eligible Linux launch. Detached startup does not confirm completion."
        ),
        errors=(
            "Check the CSV, target, population bounds, CPU budget, export name and available disk space. "
            "A busy sweep lock exits with status 75. Inspect the current owner and logs before retrying. "
            "Never delete a live lock or edit active checkpoints."
        ),
        examples=(
            "make genetic_algorithm",
            """make genetic_algorithm ARGS='--csv-path "data set/sample.csv" --target-column Class'""",
            "make genetic_algorithm ARGS='--config search.yaml --runs 1 --min-pop 20 --max-pop 20 --n-jobs 1'",
            "make genetic_algorithm DETACH=1 LOG_FILE=ga-launch.log ARGS=--config=search.yaml",
        ),
        arguments=options(),
        log_directory="paths.logs_dir",
    )
