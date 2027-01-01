"""Explain WGAN-GP audit precision, bounded generation and checkpoint timing without worker imports."""

from Scripts.help_arguments import Note

_ORDER = "CLI then YAML then built-in default."
_ALIAS = "Last hyphenated or underscore spelling wins. " + _ORDER
_SWITCH = "Last positive or negative switch wins. " + _ORDER


def _draw_notes() -> tuple[Note, ...]:
    """Separate initial population refill limits from per-class trial and repair budgets."""
    return (
        Note(
            ("--max-duplicate-refill-rounds",),
            "Integer >= 1, rounds",
            "64",
            "Minimum adaptive allowance, subject to remaining draws. Recompute from the missing rows and"
            " observed unique yield (at least 1% for estimation), with 25% extra draws and four tail rounds."
            " The effective round limit can exceed this setting.",
            "generation.max_duplicate_refill_rounds",
            _ALIAS,
        ),
        Note(
            ("--max-duplicate-draw-multiplier",),
            "Finite float >= 1, multiple of requested rows",
            "5.0",
            "Allow ceil(total requested rows * multiplier) candidate draws across the initial population and"
            " all duplicate refills, including resumed draws. At 1 there is no refill capacity. Exhaustion"
            " with a remaining class deficit fails generation and preserves the previous accepted CSV.",
            "generation.max_duplicate_draw_multiplier",
            _ALIAS,
        ),
        Note(
            ("--duplicate-refill-batch-rows",),
            "Integer >= 1, rows per refill block",
            "32768",
            "Limit each refill to the smallest of this value, the remaining draw budget and the total deficit."
            " This affects the adaptive round estimate. Initial blocks use --gen_batch_size for alignment.",
            "generation.duplicate_refill_batch_rows",
            _ALIAS,
        ),
        Note(
            ("--quality-recovery-max-draw-rows-per-class",),
            "Integer >= 1, candidate rows",
            "52000000",
            "With dynamic scaling off, cap each class independently in each new trial. A cap below the class"
            " quota prevents a complete new population. With scaling on, the cap rises as needed to allow"
            " the multiplier budget. The same rule applies separately to a repair's replacement count.",
            "generation.quality_recovery_max_draw_rows_per_class",
            _ALIAS,
        ),
        Note(
            ("--quality-recovery-max-draw-multiplier",),
            "Finite float from 1 through 20 inclusive",
            "3.0",
            "Scale the class quota or repair count by this factor and round up to whole draws. The first"
            " trial reuses the original population. Incomplete new trials cannot pass the audit. Increasing"
            " the draw allowance changes neither the required quotas nor the quality thresholds.",
            "generation.quality_recovery_max_draw_multiplier",
            _ALIAS,
        ),
    )


def quality_notes() -> tuple[Note, ...]:
    """Return ten ordered WGAN-GP contracts including legacy precision and timing fallbacks."""
    return (
        Note(
            ("--distribution-diagnostic-rows",),
            "Integer 0 or 2 through 2048 inclusive, rows per class",
            "0 (disabled)",
            "Last value wins, including zero. Limit pairwise comparisons in the persisted final audit when"
            " both samples are available. Descriptive only. Changing this setting leaves the quality policy"
            " identity unchanged and does not force regeneration of verified samples.",
            "quality.distribution_diagnostic_rows",
            _ORDER,
        ),
        Note(
            ("--preserve-source-precision",),
            "Switch, YAML boolean",
            "Off (Float32)",
            "Use Float64 for raw fitting and decoded features while retaining Float32 encoded training."
            " Precision affects provenance and journal compatibility. Supply --csv_path for variant naming"
            " or use a separate --out_file. Use --no-preserve-source-precision to request Float32.",
            "quality.preserve_source_precision",
            _SWITCH
            + " In gen mode, nonempty checkpoint settings override YAML and reject explicit conflicts."
            " Legacy settings without this field imply off.",
        ),
        *_draw_notes(),
        Note(
            ("--historical-training-time-s",),
            "Finite float > 0, seconds",
            "Unset (null)",
            "Supply only a verified training duration for --mode gen, rounded up to whole seconds for reporting."
            " Checkpoint generation rejects an override in both mode. This does not change weights or set"
            " the epoch duration.",
            "generation.historical_training_time_s",
            _ALIAS
            + " Without an override, prefer live training time outside gen, then a .timing.json sidecar"
            " matching epoch and checkpoint SHA-256, then embedded timing. Missing legacy time stays blank.",
        ),
        Note(
            ("--resume-unique-generation",),
            "Switch, YAML boolean",
            "On",
            "Persist first-unique blocks, counters and RNG state under .<output>.generation-resume beside the"
            " output. Resume matching identities only. Keep journal files trusted and private. Cleanup follows"
            " successful output and results. --no-resume-unique-generation uses memory and prevents supervised"
            " OOM recovery in gen and both modes.",
            "generation.resume_unique_generation",
            _SWITCH,
        ),
        Note(
            ("--quality-recovery-dynamic-draw-budget",),
            "Switch, YAML boolean",
            "On",
            "For each recovery quota, let scaled = ceil(quota * multiplier). On allows scaled draws even above"
            " the configured row cap. --no-quality-recovery-dynamic-draw-budget allows min(cap, scaled)."
            " Neither switch enables disabled quality recovery or changes the initial duplicate refill budget.",
            "generation.quality_recovery_dynamic_draw_budget",
            _SWITCH,
        ),
    )
