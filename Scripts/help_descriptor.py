"""Explain descriptor settings separately from their import-safe parser declarations."""

from Scripts.help_arguments import Note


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
