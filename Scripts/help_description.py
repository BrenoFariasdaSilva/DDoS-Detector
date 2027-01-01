"""Describe dataset reporting through the shared Make experiment launcher."""

from Scripts.help_descriptor import options
from Scripts.help_evaluation import delegate, experiment
from Scripts.help_pages import Operation


def description() -> Operation:
    """Bind the launcher to the offline descriptor parser and its effective settings."""
    return experiment(
        "dataset_descriptor",
        purpose="Summarize CSV datasets and assess class separability with t-SNE.",
        presets=(
            "No injected options, positional inputs or subcommands. Use full option spellings. "
            "The worker discards unknown arguments, so a typo can leave a default in effect. "
            "The supervisor rejects --version, -V, --dry-run and --dry_run. Make setup can still run first."
        ),
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. "
            "Provider selection checks telegram.enabled. In the selected file, telegram.enabled and "
            "telegram.verify_env are booleans defaulting to true. Service setup failure can suppress delivery. "
            "execution.cross_dataset_validate (boolean, true) requests a comparison for multiple dataset names. "
            "execution.play_sound (boolean, true) allows a completion sound outside Windows. "
            "paths.logs_dir sets the application log directory (path, default ./Logs)."
        ),
        inputs=(
            "Map dataset names to lists of CSV files or directories in dataset_descriptor.datasets. "
            "An empty mapping falls back to top-level datasets. Both default to empty. "
            "Generated outputs are excluded. The ignore_dirs lists under execution, dataset_descriptor and "
            "paths add directory exclusions. paths.ignore_files and dataset_descriptor.ignore_files list names "
            "or trailing paths. execution.ignore_files adds filename substrings except reserved output suffixes. "
            "These case-insensitive filters also apply to explicit CSV inputs. User lists default to empty. "
            "Check dataset_descriptor.dataset_labels for per-dataset class columns."
        ),
        outputs=(
            "Reports use paths.dataset_description_subdir (Dataset_Description) and "
            "dataset_descriptor.csv_output_suffix (_description, with .csv appended when missing). "
            "Look for TSNE_sampling_summary.csv under the working directory's report folder. "
            "Projection plots and sampling metadata use paths.data_separability_subdir (Data_Separability)."
        ),
        effects=(
            "Creates the log directory, clears the terminal and may provision Linux services, send Telegram "
            "messages, restart after OOM and reuse verified projections. File and pooled t-SNE can consume "
            "substantial memory and CPU. Detached launch success does not establish report completion."
        ),
        errors=(
            "Check missing inputs, class columns, write permissions and memory limits. "
            "Inspect the sampling summary and logs for skipped inputs or failed comparisons even on success."
        ),
        examples=(
            "make dataset_descriptor",
            """make dataset_descriptor ARGS='--config "profiles/sample set.yaml" --no-dataset-tsne'""",
            "make dataset_descriptor DETACH=1 LOG_FILE=descriptor-launch.log ARGS=--tsne-jobs=1",
        ),
        arguments=options(),
        log_directory="paths.logs_dir",
    )


def description_alias() -> Operation:
    """Expose the hyphenated spelling with the canonical script, log name and arguments."""
    return delegate("dataset-descriptor", description(), "Alias for dataset_descriptor.")
