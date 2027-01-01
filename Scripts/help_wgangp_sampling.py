"""Describe WGAN-GP sample quotas, existing-output decisions and publication without loading a model."""

from Scripts.help_arguments import Note

_LAST = "Last value wins. "
_PATH = _LAST + "Quote spaces. Relative paths use the working directory. "
_ORDER = "CLI then YAML then built-in default."
_SWITCH = "Switch, YAML boolean"


def _reuse_notes() -> tuple[Note, ...]:
    """Distinguish forced replacement from the higher-priority WGAN-GP existence filter for all aliases."""
    force = "generation.force_regenerate_samples or legacy generation.force_new_samples"
    missing = "generation.only_missing_augmented"
    force_order = (
        "Last force or no-force spelling wins over YAML. Use the legacy key only when the current key is absent."
        " Missing-only selection takes priority in either order."
    )
    missing_order = (
        "Last missing-only switch or its negative wins over YAML. The force switches control a separate setting."
    )
    return (
        Note(
            ("--force-regenerate-samples",),
            _SWITCH,
            "Off",
            "Repeatable. Bypass verified output reuse in gen and both modes. In both mode this also bypasses"
            " the pre-training output skip. Training can still resume. A real replacement requires compatible"
            " output settings and successful validation. Keep backups of prior results.",
            force,
            force_order,
        ),
        Note(
            ("--only-missing-augmented",),
            _SWITCH,
            "Off",
            "Repeatable. Only valid in gen and both modes. Skip a source before model work when its resolved"
            " output is a file, even if empty, incomplete or unverified. Skip even with forced regeneration."
            " Generation checks existence again under the output lock. Directory and results setup can still run.",
            missing,
            missing_order,
        ),
        Note(
            ("--no-only-missing-augmented",),
            _SWITCH,
            "Existence filter off",
            "Repeatable. Restore normal output verification or allow forced replacement. Use this to clear a"
            " configured missing-only filter for train mode. It does not set the force flag.",
            missing,
            missing_order,
        ),
        Note(
            ("--no-force-regenerate-samples",),
            _SWITCH,
            "Forced regeneration off",
            "Repeatable. Permit reuse subject to provenance, quality, uniqueness and allocation checks."
            " The both-mode pre-training skip requires the exact row count. Generation checks for at least the"
            " expected count. An unverified output can trigger regeneration or require a separate destination.",
            force,
            force_order,
        ),
    )


def sampling_notes() -> tuple[Note, ...]:
    """Return the ordered generation controls from checkpoint choice through the WGAN-GP inference batch size."""
    return (
        Note(
            ("--checkpoint",),
            "Trusted local generator checkpoint path",
            "Unset. Required for gen when generation proceeds",
            _PATH
            + "Use a full generator epoch checkpoint with matching source and preprocessing evidence."
            " Loading can execute code. The latest weights alone lack required metadata. In gen mode the worker"
            " checks compatibility even for ordinary reuse. Supply the matching source CSV.",
            "generation.checkpoint",
            "CLI then YAML. Training resume discovers checkpoint pairs independently. After training, both mode"
            " looks for the target epoch then the highest available epoch, falling back to the in-memory generator"
            " when no checkpoint is found.",
        ),
        Note(
            ("--n_samples",),
            "Finite nonnegative float. Ratio from 0 through 1 inclusive, absolute row count above 1",
            "1.0 (100 percent of each selected preprocessed class)",
            _LAST
            + "Floor each selected class count times the ratio independently, then sum. For example, 0.5 gives"
            " 1 and 2 rows for classes of 3 and 5 usable rows. Zero or an all-zero rounded allocation cannot"
            " produce a new dataset. Above 1 truncate to an integer total, so 10.9 requests 10 synthetic rows."
            " The parser accepts floats before these checks.",
            "generation.n_samples",
            "Trailing ARGS overrides Make N_SAMPLES then YAML then default. generation.small_class_threshold"
            " and generation.small_class_min_samples are converted to integers but impose no minimum here.",
        ),
        *_reuse_notes(),
        Note(
            ("--gen_label",),
            "Integer encoded class ID from 0 through class count minus one",
            "YAML null. Ratios cover all classes and absolute counts draw labels uniformly at random",
            _LAST
            + "Select a single training label by encoder index, including 0. Use its preprocessed population as"
            " the sole denominator for ratios or assign every absolute-count row to that class. Missing class"
            " IDs fail during allocation or vocabulary checks. Inspect the training vocabulary before choosing.",
            "generation.label",
            _ORDER,
        ),
        Note(
            ("--out_file",),
            "Writable CSV path distinct from source, checkpoint, validation inputs and output sidecars",
            "generated.csv selects automatic naming under Data_Augmentation/Samples beside the source",
            _PATH
            + "Publish synthetic rows only with .quality.json and .provenance.json receipts. Avoid symlinks and"
            " hard links. Automatic names combine the source stem, wgangp.results_suffix (_data_augmented),"
            " optional fidelity and precision suffixes and the source extension. Use a separate explicit file"
            " for generation.selection_validation.",
            "generation.out_file, paths.data_augmentation_dir and paths.data_augmentation_sample_dir",
            "Single file in gen or both mode uses CLI then YAML then automatic naming. Directory and batch"
            " processing always replace this value with a per-source path, precluding explicit validation output.",
        ),
        Note(
            ("--gen_batch_size",),
            "Positive integer candidate rows per inference batch",
            "256",
            _LAST
            + "A final partial batch is allowed. Zero and negative values fail during generation."
            " Larger batches can require more device memory. This controls model draws separately from"
            " --batch_size and --n_samples. Changing it selects a different unique-generation journal.",
            "generation.gen_batch_size",
            _ORDER,
        ),
    )
