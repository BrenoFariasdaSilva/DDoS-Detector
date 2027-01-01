"""Document conversion through the shared Make experiment launcher."""

from Scripts.help_converter import options
from Scripts.help_evaluation import experiment
from Scripts.help_pages import Operation


def conversion() -> Operation:
    """Bind the Make recipe to standalone converter options without starting the worker."""
    return experiment(
        "dataset_converter",
        purpose="Convert local datasets between supported formats without training models.",
        presets="No injected options, positional arguments or subcommands. Use full option spellings.",
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. "
            "Provider selection checks telegram.enabled. In the selected file, telegram.enabled and "
            "telegram.verify_env are booleans defaulting to true. Service setup failure can suppress delivery. "
            "Recursive discovery uses case-insensitive substring lists under dataset_converter. "
            "ignore_dirs defaults to Classifiers, Classifiers_Hyperparameters, Converted, Data_Separability, "
            "Dataset_Description, Feature_Analysis and Results. ignore_files defaults to results and summary. "
            "If recursion finds nothing, the top-level retry ignores both lists but still filters formats."
        ),
        inputs=(
            "Use --input for a file or directory or configure dataset_converter.datasets. "
            "Discovery skips .ddos-oom-work directories. Allow enough memory and free disk for multiple formats."
        ),
        outputs=(
            "Writes converted files and may publish .conversion_meta.json sidecars. "
            "A separate destination can also receive a cleaned copy in the source format. "
            "In-place cleaning uses scratch space beside the input. Use a separate destination for new results."
        ),
        effects=(
            "Creates the log directory, clears the terminal and may provision Linux services, send Telegram "
            "messages, restart after OOM and play a local completion sound. Supervised runs check completion "
            "against input bytes, settings, code identity and destination. Unsupervised runs can skip existing "
            "outputs by path alone. Detached launch success does not guarantee conversion."
        ),
        errors=(
            "Check input paths, format filters, permissions and disk space. Missing inputs can end the run "
            "without output. Inspect application and detached logs even when Make reports success."
        ),
        examples=(
            "make dataset_converter",
            """make dataset_converter ARGS='--input "data/sample set.csv" """
            """--output Converted --output-file-formats txt'""",
            "make dataset_converter DETACH=1 LOG_FILE=conversion-launch.log ARGS=--config=profiles/local.yaml",
        ),
        arguments=options(),
    )
