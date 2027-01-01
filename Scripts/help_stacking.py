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
