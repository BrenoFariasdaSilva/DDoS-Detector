"""Describe Stacking entry options without loading configuration, classifiers or runtime services."""

import argparse
from functools import partial
from typing import NoReturn
from hashlib import sha256

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import stacking_recovery_notes
from Scripts.parser_metadata import snapshot
from utils.stacking.cli_config import build_cli_parser

METADATA_SHA256 = "7bfed9ebaa0f1cc0a13acab63605280dd9b1a6055eb9ab106be82763914d0952"

_DISPLAY_SHA256 = "f9764724a443d7cde4c8e999c136714c871f68eb85d25542da97867e0a4a27b2"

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


def _mode_notes() -> tuple[Note, ...]:
    """Explain how the Stacking CLI recomputes the evaluation mode for each input path."""
    mode = "stacking.combined_files_evaluation"
    order = (
        "--both wins in any position. Otherwise the last --combined-files or --separate-files wins,"
        " then YAML true selects combined and false selects separate. CLI launch replaces execution.execution_mode"
        " even after execution.classification_mode translation."
    )
    return (
        Note(
            ("--combined-files",),
            _SWITCH,
            "On",
            "Repeatable. Pool the selected files within each directory using common numeric predictors."
            " stacking-full supplies this switch before ARGS. This is the only mode supporting feature-set"
            " workers with a selected run.",
            mode,
            order,
        ),
        Note(
            ("--separate-files",),
            _SWITCH,
            "Off",
            "Repeatable. Evaluate each selected file independently. Can override stacking-full's combined preset."
            " The mode switches leave stacking.combined_files_evaluation unchanged. Some HPO lookups still read it.",
            mode,
            order,
        ),
        Note(
            ("--both",),
            "Switch",
            "Off",
            "Repeatable. The regular pipeline evaluates separate files first, then combines them within the same"
            " input path. Cache recovery lists combined references first.",
            "CLI only",
            order,
        ),
    )


def data_notes() -> tuple[Note, ...]:
    """Return Stacking input, target, mode and output guidance in parser order without opening datasets."""
    formats = "Lowercase string, arff, csv (comma), parquet or txt (tab)"
    format_usage = (
        _LAST
        + "stacking-full supplies csv before ARGS. The parser accepts arbitrary strings. Extension lookup"
        " lowercases the value and falls back to .csv for unknown names. The loader rejects unsupported"
        " values including uppercase spellings."
    )
    return (
        Note(
            ("--verbose",),
            _SWITCH,
            "Off",
            "Repeatable. Print extra diagnostics. Ordinary progress can still appear when off."
            " stacking passes only ARGS. stacking-full enables verbosity with no inverse switch.",
            "execution.verbose",
            "The switch enables verbose output over YAML. Cache recovery forces verbosity off.",
        ),
        Note(
            ("--csv",),
            "File path string",
            "Unset, discover matching files",
            _LAST
            + "Quote spaces. Resolve relative paths from the working directory. Normal processing bypasses"
            " directory filters for this file and skips inputs whose absolute paths do not prefix the absolute"
            " file path. This prefix check can also match sibling names. Cache recovery with a directory checks"
            " that the resolved file exists inside it.",
            "execution.csv_file",
            "A nonempty CLI value overrides YAML. A single file supplied through the effective dataset path"
            " replaces this selection. Keep the dataset format consistent with the file.",
        ),
        Note(
            ("--dataset-path",),
            "Existing directory or single .csv file for normal execution",
            "Unset, use dataset.datasets",
            _LAST
            + "Quote spaces. Normal execution resolves from the working directory. A file selects its parent"
            " directory and replaces --csv. A directory retains the CSV override or scans nonrecursively with"
            " stacking.ignore_files and stacking.match_filenames_to_process. Cache statistics and model pruning"
            " require this explicit CLI option.",
            "execution.dataset_path or dataset.datasets",
            "CLI then execution.dataset_path. Any non-null path replaces the dataset map for normal processing."
            " An empty CLI path resolves to the working directory.",
        ),
        Note(
            ("--target-column",),
            "Nonblank case-sensitive source column name, YAML null for detection",
            "Unset, use the final column if candidate detection is consistent or finds no match",
            "Identical repeats allowed. Conflicting names fail parsing. Quote spaces. Use the exact name after"
            " header whitespace is stripped. The supplied value is not trimmed. A missing target, duplicate names"
            " or ambiguous automatic detection cause errors. The selected target moves last for positional readers."
            " Combined data uses attack_type.",
            "dataset.target_column, dataset.label_candidates for detection",
            "CLI then YAML then automatic detection. Detection checks candidate names and attack_type except y, then"
            " label or target substrings if needed, ignoring case. Explicit targets scope results and caches under"
            " Target-v1- followed by the first 24 hexadecimal digits of the target name's SHA-256 digest.",
        ),
        *_mode_notes(),
        Note(
            ("--stacking-results-dir",),
            "Nonblank relative directory within the dataset root",
            "Stacking",
            _LAST
            + "Quote spaces. Use a dedicated subdirectory per output scope. The Stacking output helper creates"
            " directories relative to the dataset directory or a file's parent. Avoid traversal and symlink"
            " escapes because the resolved containment check follows directory creation.",
            "stacking.results_dir",
            "Nonempty CLI then YAML then default. Target-specific scoping applies after this override.",
        ),
        Note(
            ("--dataset-file-format",),
            formats,
            "csv",
            format_usage + " Select the directory scan extension and the reader even for an explicit file.",
            "stacking.dataset_file_format",
            _ORDER,
        ),
        Note(
            ("--augmentation-file-format",),
            formats,
            "csv",
            format_usage
            + " Select the synthetic sample extension and reader independently of the original"
            " format. By default look under Data_Augmentation/Samples beside each original for its filename"
            " stem plus _data_augmented and the extension. This option alone does not enable augmentation.",
            "stacking.augmentation_file_format",
            _ORDER,
        ),
    )


def _automl_budgets() -> tuple[Note, ...]:
    """Describe trial and time limits for the two training-only Optuna studies."""
    order = _LAST + _ORDER + " Budget options alone do not enable AutoML."
    return (
        Note(
            ("--automl-trials",),
            "Integer trial count per model study",
            "50",
            "The CLI accepts any integer. Nonpositive counts allow no trials. Fresh sequential trials optimize"
            " weighted F1 on training folds. Pruned attempts count toward the limit. Without a completed model"
            " trial the pipeline returns before ensemble search and holdout evaluation.",
            "automl.n_trials",
            order,
        ),
        Note(
            ("--automl-stacking-trials",),
            "Integer trial count per AutoML ensemble study",
            "20",
            "The CLI accepts any integer. Nonpositive counts skip this search. It needs at least two distinct"
            " model types among the completed candidates retained by automl.stacking_top_n (default 5)."
            " --disable-stacking affects only the regular grid. AutoML freezes search choices before evaluating"
            " on the holdout.",
            "automl.stacking_trials",
            order,
        ),
        Note(
            ("--automl-timeout",),
            "Integer seconds per study",
            "3600 seconds",
            "The CLI accepts any integer. Optuna checks before starting each trial, so an active"
            " trial can overrun. Zero or negative prevents trials. Each study gets its own timeout. Completed"
            " counts can vary even with fixed seeds. Final evaluation and export are outside this limit.",
            "automl.timeout",
            order,
        ),
    )


def _isolated_modes() -> tuple[Note, ...]:
    """State how mutually exclusive pipeline selections normalize the final method and sidecar settings."""
    order = (
        "One CLI mode clears the opposite YAML mode. Two CLI modes conflict. With neither switch, both YAML"
        " modes true cause an error. Isolation overrides method switches in any order."
    )
    disabled = (
        " Both isolated modes disable feature selection, imported hyperparameters, augmentation, augmented testing,"
        " explainability and the memory watcher."
    )
    return (
        Note(
            ("--stacking-only",),
            _SWITCH,
            "Off",
            "Repeatable. Force StackingClassifier with full features and default model settings. Clear explicit"
            " features and exclude individual classifier rows and AutoML. Allowlist and skip rules still apply."
            + disabled,
            "stacking.stacking_only",
            order,
        ),
        Note(
            ("--automl-only",),
            _SWITCH,
            "Off",
            "Repeatable. Force AutoML on original inputs and bypass the regular classifier grid. AutoML can"
            " still search ensembles. Successful runs export to a fresh attempt directory under AutoML in"
            " the Stacking output directory."
            + disabled,
            "stacking.automl_only",
            order,
        ),
    )


def method_notes() -> tuple[Note, ...]:
    """Map the Stacking method switches, search budgets and isolated modes to their native argument order."""
    order = (
        "Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML."
        " stacking passes only ARGS. stacking-full supplies its preset before ARGS."
    )
    automl = "stacking.methods.automl"
    tuning = "stacking.methods.hyperparameter_optimization"
    ensemble = "stacking.methods.stacking"
    return (
        Note(
            ("--enable-automl",),
            _SWITCH,
            "On for the method, off in stacking-full",
            "Repeatable. Allow AutoML on original data after the combined grid. The regular separate-file grid"
            " has no such follow-up. Use --automl-only to request isolated per-file searches with --separate-files."
            " The automl.enabled field does not gate this method.",
            automl,
            order,
        ),
        Note(
            ("--disable-automl",),
            _SWITCH,
            "AutoML method on, off in stacking-full",
            "Repeatable. Skip both AutoML searches while retaining regular grid settings.",
            automl,
            order,
        ),
        *_automl_budgets(),
        Note(
            ("--enable-hyperparameters",),
            _SWITCH,
            "On, also enabled by stacking-full",
            "Repeatable. Add eligible optimized variants alongside defaults using existing HPO artifacts."
            " No optimization job starts. stacking.hpo_artifact_policy defaults to exact_or_single."
            " Missing compatible parameters can leave only defaults. Feature-aware HPO can conflict with"
            " cache-driven reruns.",
            tuning,
            order,
        ),
        Note(
            ("--disable-hyperparameters",),
            _SWITCH,
            "Imported hyperparameters on, also enabled by stacking-full",
            "Repeatable. Keep the regular grid on default model settings. AutoML search budgets are independent.",
            tuning,
            order,
        ),
        Note(
            ("--enable-stacking",),
            _SWITCH,
            "On, off in stacking-full",
            "Repeatable. Include StackingClassifier in the regular evaluation plan. With imported tuned"
            " parameters its inner predictions depend on prior tuning. This is not nested cross-validation."
            " Strict provenance rejects tuned ensemble rows.",
            ensemble,
            order,
        ),
        Note(
            ("--disable-stacking",),
            _SWITCH,
            "StackingClassifier on, off in stacking-full",
            "Repeatable. Exclude the regular ensemble. Individual models remain eligible. To skip the AutoML"
            " ensemble search too, set --automl-stacking-trials 0.",
            ensemble,
            order,
        ),
        *_isolated_modes(),
    )


def _augmentation_notes() -> tuple[Note, ...]:
    """Describe training-only augmentation, consent boundaries and deterministic row selection."""
    tests = "execution.test_data_augmentation"
    order = (
        "The last test or no-test switch wins. Omission replaces YAML with false even when YAML is true."
        " stacking-full supplies --test-augmentation before ARGS. Both isolated modes force testing off."
    )
    return (
        Note(
            ("--test-augmentation",),
            _SWITCH,
            "Off on CLI, on in stacking-full",
            "Repeatable. With stacking.methods.augmentation enabled and usable samples, compare original training"
            " with training that includes synthetic rows. Evaluation keeps the original test data fixed.",
            tests,
            order,
        ),
        Note(
            ("--no-test-augmentation",),
            _SWITCH,
            "Testing off on CLI, on in stacking-full",
            "Repeatable. Skip synthetic training comparisons while preserving the augmentation method setting.",
            tests,
            order,
        ),
        Note(
            ("--allow-generator-holdout",),
            "Switch, no value",
            "Off",
            "Repeatable. Spell --allow-generator-holdout in full. Under compatibility provenance only, allow"
            " a generator source path matching an original classification CSV for legacy manifests lacking"
            " both training_input_population and population. Other validation still applies. The generator may"
            " have seen test rows, making scores optimistic. Treat results as exploratory. This consent alone"
            " does not enable augmentation.",
            "CLI only. Strict provenance conflicts even with optional recording disabled.",
            "Consent is required on each invocation. Saved consent is discarded. Results, caches and models"
            " use a separate GeneratorHoldout directory. Comparison filenames gain a GeneratorHoldout- prefix."
            " Cached augmented rows with mismatched consent are rejected.",
        ),
        Note(
            ("--augmentation-selection",),
            "String, legacy or nested_v1",
            "legacy",
            _LAST
            + "Sample without replacement by class. Legacy uses ratio-specific seeds for 0.25, 0.50, 0.75"
            " and 1.00 synthetic rows per original training row. nested_v1 also accepts 0.05, 0.10 and 0.15"
            " and takes prefixes of a fixed per-class priority order for the same seed and population."
            " Available samples can limit quotas. The policy enters augmented model identity.",
            "stacking.augmentation_selection, stacking.augmentation_ratios, stacking.augmentation_allocation"
            " and evaluation.random_state",
            "CLI overrides the selection policy only. Ratios default to the four legacy values and allocation"
            " defaults to proportional. The evaluation seed defaults to 42 before run adjustments.",
        ),
    )


def _selection_switches() -> tuple[Note, ...]:
    """Explain display limits, comparison prerequisites and Stacking method gates."""
    order = (
        "The last enable or disable switch for this method wins over YAML. stacking passes only ARGS."
        " stacking-full enables the method before ARGS. Both isolated modes force it off."
    )
    augmentation = "stacking.methods.augmentation"
    features = "stacking.methods.feature_selection"
    return (
        Note(
            ("--top-n-features",),
            "Positive integer feature count",
            "15",
            _LAST
            + "Nonpositive CLI values fail during configuration. Limit the separate-file feature usage CSV"
            " and heatmap to the most frequent features across models, capped at available features."
            " Training predictors are unchanged.",
            "stacking.top_n_features_heatmap",
            _ORDER,
        ),
        Note(
            ("--enable-augmentation",),
            _SWITCH,
            "On",
            "Repeatable. Also request --test-augmentation and supply matching synthetic samples for ratio runs."
            " This switch does not train a generator.",
            augmentation,
            order,
        ),
        Note(
            ("--disable-augmentation",),
            _SWITCH,
            "Method on",
            "Repeatable. Suppress augmentation ratios even with --test-augmentation.",
            augmentation,
            order,
        ),
        Note(
            ("--enable-feature-selection",),
            _SWITCH,
            "On",
            "Repeatable. Permit configured predictors and selector artifacts in the regular evaluation grid."
            " Each strategy still needs its own inputs. This switch alone does not launch selector scripts.",
            features,
            order,
        ),
        Note(
            ("--disable-feature-selection",),
            _SWITCH,
            "Method on",
            "Repeatable. Restrict regular evaluation to Full Features even when --feature-sets omits full"
            " or --features supplies an explicit list.",
            features,
            order,
        ),
    )


def selection_notes() -> tuple[Note, ...]:
    """Return Stacking augmentation, feature and explanation notes in native declaration order."""
    xai = "explainability.enabled"
    xai_order = "CLI then YAML then default. Opposite switches conflict. Both isolated modes disable explanations."
    feature_order = (
        "CLI replaces the corresponding YAML settings. Disabling feature selection or choosing --stacking-only"
        " forces full features. --automl-only bypasses the regular grid."
    )
    return (
        *_augmentation_notes(),
        *_selection_switches(),
        Note(
            ("--enable-explainability",),
            _SWITCH,
            "On",
            "Repeatable. Explain eligible original-only models on original test rows. Cached metrics need"
            " the matching model artifact. SHAP, LIME, permutation and model importance have separate settings."
            " Reports use explainability.output_subdir (default explainability). RAM checks govern child process"
            " dispatch with synchronous fallback.",
            xai,
            xai_order,
        ),
        Note(
            ("--disable-explainability",),
            _SWITCH,
            "Explanations on",
            "Repeatable. Skip explanation jobs while retaining method settings and evaluation.",
            xai,
            xai_order,
        ),
        Note(
            ("--feature-sets",),
            "Comma-separated string of full, pca, rfe, ga, extra_trees",
            "All five enabled",
            _LAST
            + "Trim entries, ignore blanks, case and repeats. Unknown names fail. Only listed strategies"
            " remain enabled. An empty list clears all five toggles. Explicit predictors are independent."
            " The planner considers Full, Explicit, Extra Trees, GA, PCA and RFE in that order, subject to"
            " available artifacts and duplicate suppression.",
            "stacking.feature_sets_config.use_full, use_pca, use_rfe, use_ga and use_extra_trees in the same section",
            feature_order,
        ),
        Note(
            ("--features",),
            "Comma-separated predictor names, YAML list",
            "Empty list",
            _LAST
            + "Quote spaces. Trim entries and discard blanks. At least one nonempty name is required on CLI."
            " Add an Explicit Features set. Match without case distinctions and collapse repeated spaces."
            " Preserve first-match order and skip duplicate or missing predictors. With no matches the planner"
            " omits this set and direct assembly can fail. Persistent feature-set workers do not support this set.",
            "stacking.feature_sets_config.explicit_features",
            feature_order,
        ),
    )


def _job_notes() -> tuple[Note, ...]:
    """Distinguish estimator parallelism, PCA thread limits and combined-grid feature workers."""
    guard = (
        " Low-memory mode or total RAM at or below evaluation.ram_threshold_gb forces one"
        " (128 GiB built in, 32 GiB in config.yaml.example)."
    )
    return (
        Note(
            ("--n-jobs",),
            "Nonzero integer job count",
            "1",
            _LAST
            + "Request parallelism for supported estimators. Use -1 for all processors or 1 for serial work."
            " CLI accepts other negatives but estimator support varies. evaluation.threads_limit equal to 1"
            " also forces one job. A reduction can send a Telegram notice."
            + guard,
            "evaluation.n_jobs",
            "CLI then YAML then default, subject to the resource guard after startup summaries.",
        ),
        Note(
            ("--feature-extraction-n-jobs",),
            "Integer thread count, -1 or positive",
            "1",
            _LAST
            + "Set PCA numerical threads independently of estimator jobs. Use -1 for the CPU count."
            " Positive requests are capped at the CPU count with a fallback of one CPU."
            + guard,
            "evaluation.feature_extraction_n_jobs",
            _ORDER,
        ),
        Note(
            ("--feature-set-workers",),
            "Comma-separated full, ga, pca, rfe or extra_trees assignments to integer 0 or 1, or YAML mapping",
            "All zero, sequential feature processing",
            _LAST
            + "Example full=1,ga=1. Text keys ignore case and surrounding spaces. Empty entries are skipped."
            " An empty text map, duplicate text keys or unknown names fail. With any positive count, assign one"
            " worker to every active combined-grid strategy and none to inactive ones. Explicit Features are"
            " unsupported. Workers spawn and memory pressure can limit simultaneous work. Linux adds termination"
            " on coordinator death. With selected run IDs only one ID in combined mode is compatible.",
            "evaluation.feature_set_workers",
            "CLI replaces the whole YAML map. Omitted keys are zero. YAML null disables feature workers.",
        ),
    )


def _run_notes() -> tuple[Note, ...]:
    """Describe sparse run selection, ordinary repetition and the reporting cadence for active or waiting jobs."""
    return (
        Note(
            ("--experiment-run-workers",),
            "One comma-separated RUN=0 or RUN=1 map. Decimal IDs 1 through 4294967295 without leading zeros",
            "Empty map",
            "Example 2=1,6=1. No spaces, duplicate IDs, empty entries or repeated flags. Positive entries select"
            " only those IDs in numeric admission order regardless of --experiment-runs. Multiple IDs require"
            " Linux or macOS for execution and all feature workers off. Cache recovery can inspect multiple IDs"
            " on other platforms. CPU, memory and disk budgets can defer work. Positive selection conflicts with"
            " cached reruns, cache statistics and model pruning. Use 1=0 to clear selection.",
            "evaluation.experiment_run_workers, YAML mapping with integer or decimal string IDs and integer 0 or 1",
            "CLI replaces YAML. Malformed YAML run maps can fail before overrides. Positive selection requires"
            " valid integer seeds in the range 0 through 4294967295.",
        ),
        Note(
            ("--experiment-runs",),
            "Integer run count >= 1",
            "1",
            _LAST
            + "An absent or all-zero worker map normally schedules runs 1 through this count sequentially."
            " Run 1 keeps configured seeds. Later runs add the run ID minus one modulo 4294967295 to each base"
            " seed. Keep IDs distinct for recovery.",
            "stacking.experiment_runs",
            "CLI then YAML then default. Positive run selection and cache-driven reruns have their own allocation."
            " The count must remain valid even when selecting specific IDs.",
        ),
        Note(
            ("--training-progress-interval-minutes",),
            "Positive finite number of minutes",
            "15 minutes",
            _LAST
            + "Set the recurring training, prediction and admission wait reporting interval. Fractional minutes"
            " are allowed. Phase changes can report sooner. Watcher sampling uses a separate seconds setting.",
            "evaluation.training_progress_interval_minutes",
            _ORDER,
        ),
    )


def resource_notes() -> tuple[Note, ...]:
    """Supply ordered Stacking resource controls without starting a worker or sampling live telemetry."""
    watcher = "memory_watcher.enabled"
    order = (
        "The last watcher switch wins over YAML. stacking passes only ARGS. stacking-full enables the watcher"
        " before ARGS. Both isolated modes force it off."
    )
    return (
        *_job_notes(),
        *_run_notes(),
        Note(
            ("--low-memory",),
            _SWITCH,
            "Off",
            "Repeatable. Enable pandas low_memory for CSV and tab-separated TXT reads. The guard limits estimator"
            " jobs and PCA threads to one. This does not impose a process memory cap.",
            "execution.low_memory",
            "The switch enables this over YAML. Omission preserves YAML. No inverse switch.",
        ),
        Note(
            ("--enable-memory-watcher",),
            _SWITCH,
            "Off, on in stacking-full",
            "Repeatable. Normal execution attempts to start a diagnostic process. A unique directory under"
            " memory_watcher.output_directory (default Logs/Memory_Watch relative to the project) holds memory"
            " samples, phase events and a summary. Process tree capture defaults on and GPU capture defaults off.",
            watcher,
            order,
        ),
        Note(
            ("--disable-memory-watcher",),
            _SWITCH,
            "Watcher off, on in stacking-full",
            "Repeatable. Skip watcher startup and its allocation reports. Resource admission still applies.",
            watcher,
            order,
        ),
        Note(
            ("--memory-watch-interval-seconds",),
            "Float seconds, use a finite positive value",
            "2 seconds",
            _LAST
            + "The parser imposes no range check. The watcher sleeps at least 0.1 seconds between samples even"
            " for zero or negative requests. Sampling itself adds time. This option does not start the watcher.",
            "memory_watcher.sample_interval_seconds",
            _ORDER,
        ),
        Note(
            ("--memory-watch-threshold-percent",),
            "Float percent, use 0 through 100",
            "90 percent",
            _LAST
            + "The parser imposes no range check. The watcher uses the supplied threshold for entry at or above"
            " it and exit below it. Run and feature worker admission clamp to 0 through 100 even with the watcher"
            " disabled. Low values reduce available memory for scheduling.",
            "memory_watcher.system_memory_threshold_percent",
            _ORDER,
        ),
        Note(
            ("--enable-memory-tracemalloc",),
            _SWITCH,
            "Off",
            "Repeatable. Requires an enabled watcher for reports. Python allocation snapshots at selected phase"
            " boundaries add overhead and can miss native allocations. Text reports use the watcher run directory."
            " memory_watcher.tracemalloc_frame_depth defaults to 25 frames.",
            "memory_watcher.capture_tracemalloc",
            "The switch enables tracing over YAML. Omission preserves YAML. It does not enable the watcher.",
        ),
    )


def _combination_notes() -> tuple[Note, ...]:
    """Describe the shared four-dimensional rule language and the order of grid filtering."""
    grammar = (
        "Quote each expression. Use & for all terms in a clause and || between alternative clauses."
        " Omitted fields match anything. No parentheses, negation, &&, single |, empty terms or contradictory"
        " values in a clause. Use field=value or a bare alias. Names ignore case and separators."
        " feature or feature_set accepts full, explicit, extra_trees, ga, pca, rfe. Longer aliases include"
        " full_features, explicit_features, extra_trees_features, genetic_algorithm, ga_features, pca_components"
        " and rfe_features."
        " classifier or model accepts random_forest, svm, xgboost, xgb, logistic_regression, knn,"
        " nearest_centroid, gradient_boosting, lightgbm, lgbm, mlp, ft_transformer, tabular_resnet, resnet18,"
        " autoencoder, lstm, extra_trees, decision_tree, stacking. Bare extra_trees means the feature set."
        " Other classifier aliases include support_vector_machine, k_nearest_neighbors, mlp_neural_net,"
        " neural_net, extra_trees_classifier and stacking_classifier."
        " hyperparameters or hyperparameter_mode accepts default or optimized, optionally followed by"
        " _hyperparameters."
        " augmentation or augmentation_ratio takes integer percentages 0 through 100 without a percent sign."
        " Zero means original only."
    )
    order = (
        "Repeat to match any rule. CLI replaces the corresponding YAML list independently."
        " Apply the allowlist first, then skip rules, before cache checks. Overlaps never duplicate work."
    )
    return (
        Note(
            ("--skip-combinations",),
            "Nonempty rule string per occurrence, YAML list of strings",
            "Empty list, skip nothing",
            grammar
            + " Example --skip-combinations 'model=extra_trees & optimized & 25 || pca & svm'."
            " The legacy --skip-combination appends to the same list. Confirmed feature-worker OOM recovery"
            " can append an exact skip rule while retaining existing rules.",
            "stacking.skip_combinations",
            order,
        ),
        Note(
            ("--only-combination",),
            "Nonempty rule string per occurrence, YAML list of strings",
            "Empty list, allow every generated combination",
            grammar
            + " Example --only-combination 'full & stacking & default & 0'. Unmatched rules can leave"
            " no eligible work. Rules cannot enable missing methods. Strict provenance rejects retained"
            " StackingClassifier combinations with tuned parameters, augmentation or fixed GA, RFE, PCA or"
            " Extra Trees selection before inner folds.",
            "stacking.only_combinations",
            order,
        ),
    )


def _metric_notes() -> tuple[Note, ...]:
    """Describe quality ranking, valid current-run evidence and the separate runtime fallback setting."""
    yaml = "stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics"
    order = (
        "Repeat the same switch only. All six sorting switches are mutually exclusive."
        " Validate YAML even when disabled. A metric preset replaces criteria and disables elapsed-time sorting."
        " With no CLI override, enabled metric sorting takes priority. Incompatible with cached reruns."
    )
    usage = (
        " Rank pending classifiers within comparable groups using current-run cache evidence."
        " Prefer exact ratio and mode, then the same training mode, then the other supported training mode"
        " within the same classifier, dataset, execution, attack, feature and hyperparameter scope."
        " Missing primary scores cannot rank a classifier. Missing values sort last per criterion."
        " Ties stay stable and StackingClassifier stays last in its group."
        " Ranking cannot authorize cache reuse or dictate global worker completion order."
    )
    return (
        Note(
            ("--sort-pending-by-f1",),
            "Switch, weighted F1 from 0 to 1",
            "Off",
            "Higher weighted F1 first, then shorter positive elapsed time." + usage,
            yaml,
            order,
        ),
        Note(
            ("--sort-pending-by-accuracy",),
            "Switch, accuracy from 0 to 1",
            "Off",
            "Higher accuracy first, then shorter positive elapsed time." + usage,
            yaml,
            order,
        ),
        Note(
            ("--sort-pending-by-metrics",),
            "Switch, weighted F1 and accuracy from 0 to 1",
            "Off",
            "Higher weighted F1 first, then higher accuracy, then shorter positive elapsed time."
            " This is also the default YAML criteria order. Supply a nonempty list of distinct single-key"
            " mappings starting with weighted_f1_score or accuracy (desc). Only elapsed_time_s (asc) may"
            " follow as a time tie-breaker and must come last. Use cache_scope current_run and missing_metrics last."
            + usage,
            yaml,
            order,
        ),
        Note(
            ("--no-sort-pending-by-metrics",),
            "Switch",
            "Metric sorting off",
            "Repeatable. Conflicts with every other sorting switch. Keep the configured criteria but turn off"
            " metric ranking. Cached reruns can still use their own F1 ordering.",
            yaml,
            "Override enabled after YAML validation. Leave stacking.sort_pending_by_elapsed_time unchanged.",
        ),
    )


def rule_notes() -> tuple[Note, ...]:
    """Return Stacking filter and queue-order notes in registration order without reading cache files."""
    elapsed = "stacking.sort_pending_by_elapsed_time"
    conflict = "Repeatable. Conflicts with every other sorting switch."
    return (
        *_combination_notes(),
        Note(
            ("--sort-pending-by-elapsed-time",),
            _SWITCH,
            "Off",
            conflict
            + " Order comparable combined-grid tasks by shorter cached elapsed_time_s first."
            " Use positive finite seconds, preferring the exact-shape median, then group median, then classifier"
            " mean. Missing estimates go last and ties retain order. The sequential combined path requires"
            " complete feature metadata and keeps StackingClassifier last. Ordinary separate-file grids do not"
            " apply this elapsed-time sort.",
            elapsed,
            "CLI enables elapsed ordering and disables metric sorting after validating stacking.pending_sort."
            " Enabled YAML metric sorting otherwise takes priority.",
        ),
        Note(
            ("--no-sort-pending-by-elapsed-time",),
            _SWITCH,
            "Elapsed sorting off",
            conflict + " Disable elapsed-time queue ordering. A metric policy can still use time to break ties.",
            elapsed,
            "CLI false overrides YAML. Leave stacking.pending_sort unchanged.",
        ),
        *_metric_notes(),
    )


def _reviewed_snapshot(metadata: str) -> str:
    """Reject changes to the original Stacking declarations, including a replacement parser and snapshot pair."""
    if sha256(metadata.encode()).hexdigest() not in (METADATA_SHA256, _DISPLAY_SHA256):
        raise ValueError("Stacking parser metadata differs from the reviewed snapshot")
    return metadata


def options(parser: argparse.ArgumentParser) -> Arguments:
    """Bind the trusted offline stacking.py parser to all eight guidance groups without parsing arguments."""
    metadata = _reviewed_snapshot(snapshot(parser))
    notes = (
        *entry_notes(),
        *cache_notes(),
        *stacking_recovery_notes(),
        *data_notes(),
        *method_notes(),
        *selection_notes(),
        *resource_notes(),
        *rule_notes(),
    )
    return Arguments(parser, metadata, notes)


def section(arguments: Arguments) -> str:
    """Verify Stacking metadata and one note per action before rendering in native group order."""
    return render_arguments(arguments.parser, _reviewed_snapshot(arguments.snapshot), arguments.notes)


def display_options() -> Arguments:
    """Build display-only declarations without importing the five runtime converters or reading configuration.

    The worker supplies the real callables. Help leaves their values as text and never launches work.
    The reviewed display snapshot must match the worker apart from these five bindings.
    """
    parser = build_cli_parser(partial(argparse.ArgumentParser, prog="stacking.py"), None, None, None, None, None)
    return options(parser)


def show_help(argv: list[str]) -> NoReturn:
    """Print native usage and reviewed details on help, or exit with argparse diagnostics for malformed input."""
    arguments = display_options()
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
        raise
    arguments.parser.error("request help with -h or --help")
