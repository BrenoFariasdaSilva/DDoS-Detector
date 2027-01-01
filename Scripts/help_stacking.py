"""Describe Stacking entry options without loading configuration, classifiers or runtime services."""

from Scripts.help_arguments import Note

_LAST = "Last value wins. "
_ORDER = "Explicit CLI then YAML then built-in default."
_SWITCH = "Switch, YAML boolean"
_GB = "stacking.gradient_boosting_performance."
_RF = "stacking.random_forest_performance."


def entry_notes() -> tuple[Note, ...]:
    """Return native-order Stacking guidance for configuration, performance diagnostics and process titles."""
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", "Display usage and exit during parsing."),
        Note(
            ("--config",),
            "Path to a UTF-8 YAML mapping",
            "config.yaml beside stacking.py, then built-in defaults. No config.yaml.example fallback",
            _LAST
            + "Quote spaces. Resolve relative paths from the working directory. Normal startup checks run selection"
            " and recovery before full parsing. Invalid YAML or worker settings can stop the launch there.",
            "None",
            "An explicit path replaces discovery. Missing files leave defaults. The worker merges file settings"
            " over defaults, then applies CLI overrides. Cache recovery also consults execution.cache_recovery_only.",
        ),
        Note(
            ("--gb-profile-dir",),
            "Writable directory path outside dataset and cache directories",
            "Unset (YAML null). No fit profiles",
            _LAST
            + "Quote spaces. Prefer an absolute path. The writer expands ~, resolves relative paths from the working"
            " directory and creates missing directories. Each profiled fit attempts a gb-fit-*.json file containing"
            " timing, resources, class counts and run context, including on failure. Keep these files private.",
            _GB + "profile_directory",
            "Nonempty DDOS_GB_PROFILE_DIR then CLI then YAML. An empty effective path disables fit profiling.",
        ),
        Note(
            ("--gb-detailed-profile",),
            _SWITCH,
            "Off",
            "Repeatable. Requires an effective profile directory. Include cProfile statistics in the fit JSON."
            " Profiling adds overhead. Disable it for throughput measurements.",
            _GB + "detailed_profile",
            "DDOS_GB_DETAILED_PROFILE=1 or the CLI switch enables detail. Otherwise use YAML then default.",
        ),
        Note(
            ("--gb-training-workers",),
            "Lowercase auto or integer 0 through 4 (ASCII digits on CLI)",
            "auto, up to 4 workers",
            _LAST
            + "0 or 1 keeps native fitting. Values 2 through 4 cap concurrent class trees within a boosting stage."
            " Admission requires a supported model and library, at least 3 classes and 4096 training rows,"
            " single-job evaluation and feature extraction, no feature workers and enough CPU and memory."
            " Unsupported stages fall back to native fitting.",
            _GB + "training_workers",
            _ORDER,
        ),
        Note(
            ("--gb-prediction-block-rows",),
            "Lowercase auto or nonnegative integer rows (ASCII digits on CLI)",
            "auto, cache-sized serial blocks for eligible large queries",
            _LAST
            + "Zero uses native prediction. A positive value limits rows per call for supported dense arrays."
            " Automatic blocking requires 68 columns, at least 65536 rows, at least 13 classes and 100 or more stages."
            " In auto mode, small or unsupported inputs retain whole-array prediction.",
            _GB + "prediction_block_rows",
            "CLI overrides YAML then default. At prediction time DDOS_GB_PREDICTION_BLOCK_ROWS overrides the"
            " validated setting. It accepts auto or integer text. Negative or invalid values select zero.",
        ),
        Note(
            ("--rf-prediction-workers",),
            "Lowercase auto or one decimal digit from 0 through 8",
            "auto, up to 4 workers",
            _LAST
            + "0 or 1 uses native inference. Values 2 through 8 cap prediction threads only. Parallel inference"
            " requires a supported in-memory forest, a sequential single-job owner without feature workers, at least"
            " 65536 query rows and sufficient CPU and memory. Otherwise use native prediction.",
            _RF + "prediction_workers",
            _ORDER,
        ),
        Note(
            ("--rf-profile",),
            _SWITCH,
            "Off",
            "Repeatable. Excludes --no-rf-profile. Log prefixed JSON to stderr for Random Forest predictions,"
            " including elapsed time, worker count and the reason for native fallback.",
            _RF + "profile",
            _ORDER,
        ),
        Note(
            ("--no-rf-profile",),
            _SWITCH,
            "Off",
            "Repeatable. Excludes --rf-profile. Suppress per-call prediction diagnostics without changing worker caps.",
            _RF + "profile",
            "Explicit false overrides YAML true. Omit both switches to inherit YAML or the default.",
        ),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            _LAST
            + "Quote spaces. Leading and trailing whitespace is stripped. Supervisors and workers may add role"
            " labels. The coordinator warns after configuration if setproctitle is unavailable.",
            "process_name, runtime.process_name, execution.process_name or stacking.process_name",
            "CLI then the first non-null YAML name in the listed order, then the generated title.",
        ),
    )


def _model_notes() -> tuple[Note, ...]:
    """Distinguish Stacking artifact retention from historical evaluation repair and ordinary cache reuse."""
    recovery = "stacking.model_recovery"
    retention = "stacking.keep_trained_models"
    return (
        Note(
            ("--skip-train-if-model-exists",),
            _SWITCH,
            "Off",
            "Repeatable. Despite the flag name, this setting alone does not load a model or bypass fitting."
            " It requires model retention, blocks pruning and disables sequential combined preprocessing reuse."
            " Cache misses can still train.",
            "execution.skip_train_if_model_exists",
            "The switch enables this policy. Omit it to inherit YAML or the default.",
        ),
        Note(
            ("--enable-model-recovery",),
            _SWITCH,
            "Off",
            "Repeatable. Excludes --disable-model-recovery. Eligible runs can read saved models and evaluation"
            " evidence to backfill missing metrics in cache and final results. Requires model retention and"
            " disables sequential combined preprocessing reuse.",
            recovery,
            "The CLI requires explicit opt-in. Omitting both switches overrides YAML true with false.",
        ),
        Note(
            ("--disable-model-recovery",),
            _SWITCH,
            "Historical recovery off",
            "Repeatable. Excludes --enable-model-recovery. Ordinary cache hits and cached reruns remain available.",
            recovery,
            "Explicit false and the CLI default both override YAML.",
        ),
        Note(
            ("--keep-trained-models",),
            _SWITCH,
            "Off",
            "Repeatable. Excludes --discard-completed-models. Retain completed classifier artifacts for later use."
            " Allow disk space for exports. This blocks offline pruning.",
            retention,
            "Explicit true overrides YAML. Omit both switches to inherit the validated boolean or default.",
        ),
        Note(
            ("--discard-completed-models",),
            _SWITCH,
            "Retain only when required",
            "Repeatable. Excludes --keep-trained-models. Avoid optional exports without deleting existing files."
            " Historical recovery, skip-train, original-only explainability and required model consumers still"
            " retain artifacts. AutoML best-model export is separate.",
            retention,
            "Explicit false overrides YAML true. Omit both switches to inherit the validated boolean or default.",
        ),
    )


def cache_notes() -> tuple[Note, ...]:
    """Return Stacking cache controls in parser order, including inspection, maintenance and bounded reruns."""
    maintenance = (
        "CLI only. Requires an explicit --dataset-path and no positive run workers."
        " Clear run selection with --experiment-run-workers 1=0. Recovery reporting takes precedence."
    )
    return (
        Note(
            ("--cache-recovery-only",),
            _SWITCH,
            "Off",
            "Repeatable. Spell the switch in full to bypass supervision. Inspect selected runs, cache coverage"
            " and resource estimates without training or repairing results. Supply an existing --dataset-path"
            " or --csv, or set execution.dataset_path or execution.csv_file. Quote spaces.",
            "execution.cache_recovery_only",
            "The exact switch or YAML true selects reporting before statistics or pruning. Normal argument and"
            " configuration checks still apply. No CLI switch cancels YAML true.",
        ),
        Note(
            ("--cache-recovery-format",),
            "String, summary, json or csv",
            "summary",
            _LAST
            + "Choose human-readable totals, a JSON report or CSV details on stdout."
            " This option alone does not enable read-only mode.",
            "execution.cache_recovery_format",
            "The CLI default summary overrides YAML even when the option is omitted.",
        ),
        *_model_notes(),
        Note(
            ("--cache-statistics-only",),
            "Switch",
            "Off",
            "Repeatable. Excludes --prune-completed-models. Use an existing dataset path."
            " Read all cache families and runs. A shared interprocess lock requires an existing sibling lock file."
            " Without it only the local thread lock applies. Avoid concurrent writers. Write CSV and PNG reports"
            " under Statistics"
            " with an exclusive Manifest.csv lock. Exit before training.",
            "None. stacking.cache_statistics.enabled controls automatic refresh only (boolean, default true).",
            maintenance,
        ),
        Note(
            ("--prune-completed-models",),
            "String, preview or apply",
            "Off",
            _LAST
            + "Excludes --cache-statistics-only. Use one existing source file or combined dataset directory."
            " Stop all readers and writers, including other checkouts. Disable retention, historical recovery,"
            " skip-train and explainability. Both modes take a nonblocking exclusive session lock and lock artifact"
            " directories. Never remove lock files. Preview first. Apply permanently deletes eligible binaries"
            " and original metadata after saving .retired.json receipts. Requires unique links, matching primary"
            " and backup rows, verified model metadata and confusion matrices. Inspect partial failures."
            " CSV files, backups, PCA and AutoML artifacts remain.",
            "None",
            maintenance,
        ),
        Note(
            ("--rerun-cached-experiments",),
            "Optional positive integer. YAML true means 1 and false, null or 0 disables reruns",
            "Off (0). A bare switch requests 1",
            _LAST
            + "Target total coverage for runs 1 through the requested count, subject to --max-cached-experiments."
            " Skip completed destinations and train missing compatible cached combinations in descending cached F1"
            " order. Excludes positive run workers and enabled pending metric sorting.",
            "stacking.rerun_cached_experiments",
            _ORDER,
        ),
        Note(
            ("--max-cached-experiments",),
            "Positive integer. YAML null or false removes the cap",
            "Unlimited",
            _LAST
            + "Cap the requested total number of logical runs. Never delete higher runs or limit rows per run."
            " The CLI cap requires --rerun-cached-experiments on the same command even when YAML enables reruns.",
            "stacking.max_cached_experiments",
            _ORDER,
        ),
    )
