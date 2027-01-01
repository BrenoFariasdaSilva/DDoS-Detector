"""Explain genetic feature selection without importing the training pipeline."""

from Scripts.help_arguments import Note

_GA = "genetic_algorithm."
_ORDER = "CLI then YAML then built-in default."
_LAST = "Last value wins. "
_SWITCH = "Switch, YAML boolean"


def _inputs() -> tuple[Note, ...]:
    """Distinguish worker discovery, single-file input and training population controls."""
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Display usage and exit during parsing."),
        Note(
            ("--config",),
            "File path ending in .yaml, .yml or .env (case sensitive)",
            "First available config.yaml, config.yml or .env in the working directory",
            _LAST + "Use YAML for nested settings. The worker reads dotenv keys as a flat mapping.",
            "None",
            "An explicit path replaces discovery. Missing or unsupported files give no worker overrides.",
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            _LAST + "Applied before configuration and resolved again after merging.",
            "process_name, runtime.process_name, execution.process_name or genetic_algorithm.process_name",
            "CLI then first configured value in that order then generated title.",
        ),
        Note(
            ("--csv-path",),
            "Readable CSV file path",
            "./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv",
            _LAST + "Supply a file. The sweep reads one CSV directly even though parser help mentions a directory.",
            "paths.csv_path",
            "Nonempty CLI path then nonempty YAML path then built-in file.",
        ),
        Note(
            ("--target-column",),
            "Nonempty column name present in the raw CSV",
            "Final column subject to dataset.label_candidates checks",
            _LAST + "Resolve ambiguous labels explicitly before preprocessing.",
            "dataset.target_column",
            _ORDER,
        ),
        Note(
            ("--files-to-ignore",),
            "Zero or more space-separated filenames or paths",
            "Empty list",
            "Last list replaces earlier lists. Omit values to clear. Exact matches apply to directory discovery only,"
            " so this will not exclude the direct CSV input.",
            "dataset.files_to_ignore",
            _ORDER,
        ),
        Note(
            ("--test-size",),
            "Floating-point fraction between 0 and 1",
            "0.2",
            _LAST + "Clamped to dataset.min_test_fraction and dataset.max_test_fraction (0.05 and 0.50 by default).",
            "dataset.test_size",
            _ORDER,
        ),
    )
