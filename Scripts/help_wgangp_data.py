"""Describe WGAN-GP data loading and checkpoint schema constraints without reading training artifacts."""

from Scripts.help_arguments import Note

_VARIANCE_ORDER = (
    "--no_remove_zero_variance wins in either order. Otherwise --remove_zero_variance overrides YAML."
    " In gen mode a saved setting replaces YAML and rejects a conflicting explicit choice."
)


def data_notes() -> tuple[Note, ...]:
    """Return the four final WGAN-GP data actions in declaration order, including both variance switches."""
    return (
        Note(
            ("--feature_dim",),
            "Integer, encoded feature count compatible with the checkpoint. No parser range check.",
            "Unset (null), infer for checkpoint generation",
            "Training takes its width from the transformed dataset. When rebuilding the generator, a V5"
            " scaler's model_feature_dim fixes the mixed feature width, which can differ from the raw column"
            " count. A configured mismatch fails. Legacy width lookup uses the supplied integer or the first"
            " dimension of scaler.mean_ and fails on missing or scalar means without an override. Supplying"
            " a width cannot make a legacy scaler compatible with strict class-conditional generation.",
            "generation.feature_dim",
            "Last CLI value wins over YAML. Neither can override a known V5 width.",
        ),
        Note(
            ("--num_workers",),
            "Integer >= 0, training DataLoader subprocesses. Negative values parse but fail at the loader.",
            "8 configured, effectively 0 with fast in-memory batches enabled by default",
            "Zero loads in the training process and disables persistent workers and prefetching. Positive"
            " counts prevent GPU-resident source caching. With fast batches off and no explicit override,"
            " use floor(3 * available RAM / CSV size) capped at logical CPUs for a nonempty file with psutil."
            " Without psutil use the nonnegative configured count. Only on CUDA, a legacy automatic zero"
            " becomes the logical CPU count if total RAM is unknown or at least 8 GiB.",
            "dataloader.num_workers, dataloader.fast_in_memory_batches, dataloader.num_workers_cli_override",
            "Last CLI value wins over YAML and sets the override marker. Explicit counts including zero"
            " bypass automatic adjustment and the CPU cap on all platforms.",
        ),
        Note(
            ("--remove_zero_variance",),
            "Switch, YAML boolean",
            "Switch absent, removal enabled by default",
            "Repeatable. Drop numeric predictors with exactly zero population variance after row cleaning"
            " and before feature selection. The label is excluded. Naming a dropped column in --feature_cols"
            " fails validation. This setting is recorded in training provenance.",
            "dataset.remove_zero_variance",
            _VARIANCE_ORDER,
        ),
        Note(
            ("--no_remove_zero_variance",),
            "Switch, YAML boolean",
            "Switch absent, removal enabled by default",
            "Repeatable. Keep constant numeric predictors during preprocessing. Index metadata exclusion,"
            " row cleaning and feature selection still apply. The restored preprocessing setting also applies"
            " when missing checkpoint objects must be reconstructed from the source CSV.",
            "dataset.remove_zero_variance",
            _VARIANCE_ORDER,
        ),
    )
