"""Describe WGAN-GP launch and input choices without opening configuration, checkpoints or training data."""

from Scripts.help_arguments import Note

_LAST = "Last value wins. "
_ORDER = "CLI then YAML then built-in default."
_PATH = _LAST + "Quote spaces. Relative paths use the working directory. "
_SCHEMA = (
    "Training uses CLI then YAML then default. In gen mode a saved training setting replaces YAML and"
    " conflicts with a different explicit CLI value."
)


def _launch_notes() -> tuple[Note, ...]:
    """Describe WGAN-GP startup checks, title resolution, diagnostics and mode dispatch in parser order."""
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Display usage and exit during parsing."),
        Note(
            ("--config",),
            "Path to a YAML mapping",
            "config.yaml then config.yaml.example then built-in defaults",
            _PATH
            + "Use a trusted file. The supervisor checks settings before full parsing. An explicit missing file"
            " prevents OOM retries. An existing file without a .yaml or .yml suffix (case insensitive) also"
            " bypasses OOM supervision, including the example file.",
            "None",
            "The worker selects the explicit path instead of config.yaml. If absent on disk it tries"
            " config.yaml.example. Read or parse failure there or in an existing primary file leaves defaults"
            " without another lookup. CLI overrides the selected file merged over defaults.",
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            _LAST
            + "Quote spaces. Surrounding whitespace is stripped. Titles are visible to other users."
            " Normal startup requires setproctitle even for the generated name.",
            "process_name, runtime.process_name, execution.process_name, wgangp.process_name",
            "Apply the CLI or generated title before loading settings. Then prefer CLI, the first non-null YAML"
            " name in the listed order, then the generated title.",
        ),
        Note(
            ("--verbose",),
            "Switch, YAML boolean",
            "Off",
            "Repeatable. Show additional discovery and preprocessing diagnostics. Ordinary progress still prints"
            " when disabled. File logging is independent.",
            "execution.verbose",
            "CLI enables verbosity. Omission preserves YAML. No inverse switch.",
        ),
        Note(
            ("--no_sound",),
            "Switch, YAML boolean for playback",
            "Playback enabled, skipped on Windows",
            "Repeatable. Suppress the completion sound registered at successful exit. Telegram is independent."
            " Playback needs an existing sound.file and a local player from sound.commands.",
            "sound.enabled",
            "CLI forces false. Omission preserves YAML. execution.play_sound does not control this callback.",
        ),
        Note(
            ("--mode",),
            "Lowercase train, gen or both",
            "both",
            _LAST
            + "train fits only and conflicts with --only-missing-augmented. gen requires a trusted checkpoint"
            " (--checkpoint or generation.checkpoint) for generation. both trains then generates using the saved"
            " checkpoint or in-memory model. Existing outputs can skip work. Use only the listed modes in YAML.",
            "wgangp.mode",
            "Trailing ARGS overrides Make MODE, then YAML then default. wgangp.execution_mode does not select"
            " this pipeline.",
        ),
    )


def input_notes() -> tuple[Note, ...]:
    """Return WGAN-GP entry, source schema and directory guidance, excluding shared recovery declarations."""
    return (
        *_launch_notes(),
        Note(
            ("--csv_path",),
            "Labeled CSV file or directory path, YAML null for batch",
            "Batch over dataset.datasets, initially ./Datasets/CICDDoS2019/01-12/ and ./Datasets/CICDDoS2019/03-11/",
            _PATH
            + """Make forwards CSV_PATH unquoted. For spaces omit CSV_PATH. Use ARGS='--csv_path "data set/a.csv"'."""
            " Batch skips missing directories. Directory scans are nonrecursive and match .csv ignoring case."
            " execution.ignore_files excludes exact basenames or joined paths (default _data_augmented)."
            " execution.match_filenames_to_process restricts exact basenames (default unrestricted)."
            " wgangp.generating_order accepts"
            " Ascending or Descending by size, otherwise sorted paths (off by default, Ascending in the example).",
            "wgangp.csv_path or dataset.datasets",
            "Trailing ARGS overrides Make CSV_PATH then YAML. Only a null effective path selects batch, regardless"
            " of Make's status message. Any non-directory path selects single-file processing without the filters.",
        ),
        Note(
            ("--label_col",),
            "Case-sensitive column name",
            "Label",
            _LAST
            + "Quote spaces. Headers are stripped and must be unique. If absent, try the first lowercased header"
            " matching dataset.label_candidates (label, class, target, y, category), then the first containing"
            " target or label. Missing labels on retained rows fail training. Generated CSVs use the source label.",
            "wgangp.label_col",
            _SCHEMA,
        ),
        Note(
            ("--feature_cols",),
            "One or more space-separated names, YAML list or null",
            "All eligible numeric predictors in source order",
            "The last list replaces earlier lists. Quote each name with spaces. Keep names unique and ordered."
            " Exclude the label and index metadata. Invalid rows are filtered across numeric predictors before"
            " selection. Missing or filtered columns fail training, including constants removed when"
            " dataset.remove_zero_variance is true (default).",
            "wgangp.feature_cols",
            _SCHEMA,
        ),
        Note(
            ("--out_dir",),
            "Writable directory path",
            "outputs",
            _PATH
            + "Training creates this directory as a fallback for checkpoints and plots. CSV training saves"
            " checkpoints under Data_Augmentation/Checkpoints beside the input. Keep paths.data_augmentation_dir"
            " and paths.checkpoint_subdir consistent for lookup. Worker logs and sample paths are independent.",
            "paths.out_dir",
            _ORDER,
        ),
        Note(
            ("--logs_dir",),
            "Writable directory path",
            "./Logs",
            _PATH
            + "With logging.enabled true (default), create the directory and redirect worker output to wgangp.log."
            " logging.clean defaults to true and clears the log on an initial unsupervised attempt. Otherwise"
            " the logger appends. Make LOG_DIR and LOG_FILE separately control detached output on Unix.",
            "paths.logs_dir",
            _ORDER,
        ),
    )
