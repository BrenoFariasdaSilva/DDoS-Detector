"""Explain descriptor settings separately from their import-safe parser declarations."""

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.parser_metadata import snapshot
from utils.descriptor_cli import parser


def _setting(flag: str, values: str, default: str, usage: str, description: str = "") -> Note:
    """Associate a single switch with the descriptor section and its normalized destination."""
    key = flag.removeprefix("--").replace("-", "_")
    return Note(
        (flag,),
        values,
        default,
        "Last value wins. " + usage,
        "dataset_descriptor." + key,
        "CLI then YAML then built-in default.",
        description,
    )


def _pairs() -> tuple[Note, ...]:
    """Separate configuration-only toggles from active switches and preserve mixed spellings."""
    notes = []
    for key, label in (
        ("include_preprocessing_metrics", "preprocessing metrics"),
        ("include_data_augmentation_info", "augmentation information"),
        ("generate_table_image", "table images"),
        ("dropna_before_analysis", "dropping missing rows"),
        ("compute_class_distribution", "class distribution"),
        ("compute_feature_statistics", "feature statistics"),
    ):
        for prefix, value in (("--", "true"), ("--no-", "false")):
            notes.append(
                Note(
                    (prefix + key,),
                    "Switch, YAML boolean",
                    "false" if key == "dropna_before_analysis" else "true",
                    "Last switch wins. Validated and stored. The current report path does not branch on this setting.",
                    "dataset_descriptor." + key,
                    "CLI then YAML then built-in default.",
                    f"Set the preference for {label} to {value}",
                )
            )
    return tuple(notes)


def _report() -> tuple[Note, ...]:
    """Distinguish output naming, label selection and streaming controls from report preferences."""
    return (
        *_pairs(),
        _setting(
            "--table_image_format",
            "Extension string without a leading dot",
            "png",
            "Use png. The renderer produces PNG bytes even if the suffix changes. Tables over 100 rows skip this"
            " export.",
            "Choose the report image extension",
        ),
        _setting(
            "--csv_output_suffix",
            "Filename suffix string",
            "_description",
            "Use a plain filename component. The report resolver appends .csv if absent.",
            "Name descriptor CSV reports",
        ),
        Note(
            ("--class_column_name",),
            "Column name string",
            "Label",
            "Last value wins. Quote spaces. The descriptor strips surrounding whitespace.",
            "dataset_descriptor.class_column_name and dataset_descriptor.dataset_labels",
            "A dataset-specific label overrides even the CLI name, then CLI, YAML name and default.",
            "Request the class column",
        ),
        _setting(
            "--round_decimals",
            "Integer >= 0",
            "4",
            "Validated and stored. The current report code does not use this value to round statistics.",
            "Set the decimal precision preference",
        ),
        _setting(
            "--batch_threshold_gb",
            "Positive number in GiB, or YAML null",
            "null (automatic chunk sizing)",
            "Can lower the streaming chunk target. Does not guarantee a process memory limit.",
            "Limit the target size of CSV batches",
        ),
    )


def _startup() -> tuple[Note, ...]:
    """Explain early configuration selection, repeated title assignment and low-memory conflicts."""
    return (
        Note(
            ("-h",),
            "Switch",
            "Off",
            "Use alone. Prefer full option names across startup parsers.",
            "None",
            "Help exits before analysis.",
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            "Last value wins. Requires setproctitle. Applied before reading configuration and removed from overrides.",
            "process_name, runtime.process_name, execution.process_name or dataset_descriptor.process_name",
            "After loading, the first configured title in that order or a generated title replaces the CLI title.",
            "Set a preliminary process title",
        ),
        Note(
            ("--config",),
            "YAML mapping file path",
            "config.yaml in the working directory",
            "Last value wins. Quote spaces. An existing non-YAML extension bypasses primary-process supervision.",
            "dataset_descriptor.datasets then top-level datasets, both default to no inputs",
            "CLI selects the file. The worker treats missing or unreadable files as empty overrides.",
            "Choose descriptor settings and dataset paths",
        ),
        *(
            Note(
                (flag,),
                "Switch, YAML boolean",
                "true",
                "Repeatable. Opposing switches conflict. The chunked projection reader sets low_memory to false.",
                "dataset_descriptor.low_memory",
                "CLI then YAML then built-in default.",
                f"{verb} low-memory mode for readers that accept it",
            )
            for flag, verb in (("--low-memory", "Enable"), ("--no-low-memory", "Disable"))
        ),
    )


def _sampling() -> tuple[Note, ...]:
    """Document validated limits separately from workload-dependent sampling decisions."""
    switch = "Switch, YAML boolean"
    return (
        _setting(
            "--descriptor-memory-mb",
            "Integer >= 256 MiB",
            "24576 MiB",
            "Soft workspace budget. Streaming also checks available memory. This is not a process limit.",
        ),
        _setting(
            "--tsne-drop-empty-columns",
            switch,
            "false",
            "Projection-only retry. Report statistics retain the original columns.",
        ),
        _setting(
            "--retry-skipped",
            switch,
            "false",
            "Bypasses the normal completed-report shortcut. Does not relax sample acceptance.",
        ),
        _setting(
            "--dataset-tsne",
            switch,
            "true",
            "Last of the paired switches wins. Adds a pooled projection to the per-file analysis.",
        ),
        Note(
            ("--no-dataset-tsne",),
            switch,
            "Pooling enabled",
            "Last of the paired switches wins. Per-file projections remain eligible.",
            "dataset_descriptor.dataset_tsne",
            "CLI then YAML then built-in default.",
            "Disable the additional pooled projection",
        ),
        _setting(
            "--tsne-variability-percent",
            "Number greater than 0 and at most 100",
            "95 percent",
            "At 95 the relative variance tolerance is 5 percent. All classes must pass or the projection is skipped.",
        ),
        _setting(
            "--tsne-max-samples",
            "Integer >= 32 rows",
            "2000000 rows",
            "Upper bound on the selected sample. Class quotas, population and workspace can limit the sample. "
            "The first search tier is capped at 150000 rows. Larger tiers follow failed searches.",
        ),
        _setting(
            "--tsne-max-iter",
            "Integer >= 251",
            "1000",
            "Upper bound per embedding. Does not control sample selection.",
        ),
        _setting(
            "--tsne-jobs",
            "Integer >= 1",
            "1",
            "Sets n_jobs and limits OpenMP during fitting. BLAS is limited to one thread.",
        ),
        _setting(
            "--tsne-heartbeat-seconds",
            "Integer >= 1 second",
            "60 seconds",
            "Controls stage progress messages during long calls.",
        ),
    )


def descriptor_notes() -> tuple[Note, ...]:
    """Combine effective worker settings with the shared recovery and provenance controls."""
    return (*_startup(), *_report(), *_sampling(), *recovery_notes("dataset_descriptor"))


def options(prog: str = "dataset_descriptor.py") -> Arguments:
    """Build discovery arguments with the descriptor's historical usage heading."""
    cli = parser(prog, help_enabled=True)
    cli.description = "Dataset descriptor options"
    return Arguments(cli, snapshot(cli), descriptor_notes())


def section(arguments: Arguments) -> str:
    """Render the same reviewed section for native and Make help."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def print_help(prog: str) -> None:
    """Print native usage and effective settings without parsing operational arguments."""
    arguments = options(prog)
    details = section(arguments)
    arguments.parser.print_help()
    print("\nArgument details")
    print(details)
