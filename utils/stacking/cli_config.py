"""Stacking CLI registration and ordered configuration override stages.

Keep the original argument defaults, precedence and validation order.
"""

from utils.oom_policy import add_oom_recovery_arguments, apply_oom_cli_overrides
from utils.stacking.augmentation_selection import NESTED_SELECTION
from utils.stacking.run_selection import register_workers
from utils.stacking.target_resolution import TargetColumn


def _register_cache_recovery(parser):
    """Add read-only recovery reporting with its historical summary default."""
    parser.add_argument(
        "--cache-recovery-only",
        action="store_true",
        default=None,
        help="Report recovery for every configured run without training or modifying artifacts",
    )
    parser.add_argument(
        "--cache-recovery-format",
        choices=("summary", "json", "csv"),
        default="summary",
        help="Read-only recovery report format, written to standard output",
    )


def _register_cache_maintenance(parser):
    """Keep statistics refresh and model pruning mutually exclusive without grouping retention flags."""
    maintenance_group = parser.add_mutually_exclusive_group()
    maintenance_group.add_argument(
        '--cache-statistics-only',
        action='store_true',
        help='Refresh reports for all cached runs in the explicit dataset output directory; do not train',
    )
    maintenance_group.add_argument(
        '--prune-completed-models',
        choices=('preview', 'apply'),
        default=None,
        help=(
            'Offline maintenance only: preview or delete verified completed classifier binaries for one '
            'explicit --dataset-path; stop all other jobs first'
        ),
    )


def _register_cache_counts(parser, validate_cached_rerun_count, validate_max_cached_experiments):
    """Bind separate validators for the optional rerun count and required maximum value when supplied."""
    parser.add_argument(
        "--rerun-cached-experiments",
        dest="rerun_cached_experiments",
        nargs="?",
        const=1,
        default=None,
        type=validate_cached_rerun_count,
        help=(
            "Ensure cached experiments have every run from 1 through requested total, "
            "ordered by descending cached F1 score"
        ),
    )
    parser.add_argument(
        "--max-cached-experiments",
        dest="max_cached_experiments",
        type=validate_max_cached_experiments,
        default=None,
        help="Maximum total logical cached result runs allowed in cached rerun mode",
    )


def register_pipeline_options(parser, validate_cached_rerun_count, validate_max_cached_experiments):
    """Add Stacking options to the supplied parser in place, preserving native help and conflict order.

    Registration stores the two cache count validators without calling them. During parsing, explicit
    rerun and maximum values use their respective validators. A bare rerun flag supplies the integer 1.
    """
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    _register_cache_recovery(parser)
    parser.add_argument(
        '--skip-train-if-model-exists',
        dest='skip_train',
        action='store_true',
        help='Load existing models instead of retraining',
    )
    parser.add_argument("--csv", type=str, default=None, help="Path to specific CSV file to process")
    parser.add_argument(
        '--dataset-path',
        type=str,
        default=None,
        help='Path to a dataset directory or single CSV file to process',
    )
    parser.add_argument(
        '--enable-automl',
        dest='enable_automl',
        action='store_true',
        default=None,
        help='Enable AutoML pipeline method toggle',
    )  # Enable AutoML via CLI
    parser.add_argument(
        '--disable-automl',
        dest='enable_automl',
        action='store_false',
        help='Disable AutoML pipeline method toggle',
    )  # Disable AutoML via CLI
    parser.add_argument(
        "--target-column",
        action=TargetColumn,
        help="Exact normalized classification target name (overrides dataset.target_column)",
    )
    parser.add_argument("--automl-trials", type=int, default=None, help="Number of AutoML trials")
    parser.add_argument("--automl-stacking-trials", type=int, default=None, help="Number of stacking trials")
    parser.add_argument("--automl-timeout", type=int, default=None, help="AutoML timeout in seconds")
    parser.add_argument("--test-augmentation", action="store_true", help="Enable data augmentation testing")
    parser.add_argument(
        '--no-test-augmentation',
        dest='test_augmentation',
        action='store_false',
        help='Disable data augmentation testing',
    )
    parser.add_argument(
        "--allow-generator-holdout",
        action="store_true",
        help=(
            "Exploratory augmentation only (CLI switch, default off, no value). Permit a legacy generator "
            "whose recorded source is an original classification CSV. Test scores may be optimistic. "
            "Requires compatibility provenance. Writes separate GeneratorHoldout results and caches."
        ),
    )
    parser.add_argument(
        "--augmentation-selection",
        choices=("legacy", NESTED_SELECTION),
        help="Override the reproducible synthetic row selection policy",
    )
    parser.add_argument(
        '--combined-files',
        dest='combined_files_flag',
        action='store_true',
        default=None,
        help='Enable combined files evaluation mode (directory-based batch processing)',
    )  # Sets combined files evaluation mode
    parser.add_argument(
        '--separate-files',
        dest='combined_files_flag',
        action='store_false',
        help='Enable separate files evaluation mode (single-file processing)',
    )  # Sets separate files evaluation mode
    parser.add_argument(
        '--both',
        action='store_true',
        help='Run both separate_files and combined_files pipelines sequentially',
    )  # Runs both modes in sequence
    parser.add_argument(
        '--stacking-results-dir',
        type=str,
        default=None,
        help='Directory to save stacking results (relative to dataset root)',
    )
    parser.add_argument(
        '--top-n-features',
        dest='top_n_features',
        type=int,
        default=None,
        help='Number of top features to show in heatmap (overrides config)',
    )
    parser.add_argument(
        '--enable-augmentation',
        dest='enable_augmentation',
        action='store_true',
        default=None,
        help='Enable data augmentation method toggle',
    )
    parser.add_argument(
        '--disable-augmentation',
        dest='enable_augmentation',
        action='store_false',
        help='Disable data augmentation method toggle',
    )
    parser.add_argument(
        '--enable-feature-selection',
        dest='enable_feature_selection',
        action='store_true',
        default=None,
        help='Enable feature selection method toggle',
    )
    parser.add_argument(
        '--disable-feature-selection',
        dest='enable_feature_selection',
        action='store_false',
        help='Disable feature selection method toggle',
    )
    parser.add_argument(
        '--enable-hyperparameters',
        dest='enable_hyperparameters',
        action='store_true',
        default=None,
        help='Enable hyperparameter optimization method toggle',
    )
    parser.add_argument(
        '--disable-hyperparameters',
        dest='enable_hyperparameters',
        action='store_false',
        help='Disable hyperparameter optimization method toggle',
    )
    parser.add_argument(
        '--enable-stacking',
        dest='enable_stacking',
        action='store_true',
        default=None,
        help='Enable stacking classifier evaluation',
    )
    parser.add_argument(
        '--disable-stacking',
        dest='enable_stacking',
        action='store_false',
        help='Disable stacking classifier evaluation',
    )
    # Prevent two isolated pipeline modes from being requested together.
    isolated_mode_group = parser.add_mutually_exclusive_group()
    isolated_mode_group.add_argument(
        '--stacking-only',
        action='store_true',
        default=None,
        help='Run only StackingClassifier with full features and default hyperparameters',
    )  # Select the isolated stacking-classifier pipeline.
    isolated_mode_group.add_argument(
        '--automl-only',
        action='store_true',
        default=None,
        help='Run only the AutoML pipeline without the regular classifier grid',
    )  # Select the isolated AutoML pipeline.
    # Prevent contradictory explainability overrides in one invocation.
    explainability_group = parser.add_mutually_exclusive_group()
    explainability_group.add_argument(
        '--enable-explainability',
        dest='enable_explainability',
        action='store_true',
        help='Enable model explainability (overrides config)',
    )  # Force the explainability pipeline on from the CLI.
    explainability_group.add_argument(
        '--disable-explainability',
        dest='enable_explainability',
        action='store_false',
        help='Disable model explainability (overrides config)',
    )  # Force the explainability pipeline off from the CLI.
    # Preserve the YAML/default setting when neither explainability flag is provided.
    parser.set_defaults(enable_explainability=None)
    model_recovery_group = parser.add_mutually_exclusive_group()  # Prevent contradictory recovery overrides.
    model_recovery_group.add_argument(  # Add the explicit historical recovery enable flag.
        "--enable-model-recovery",
        dest="enable_model_recovery",
        action="store_true",
        help="Enable historical persisted-model recovery for missing recoverable metrics and artifacts",
    )
    model_recovery_group.add_argument(  # Add the explicit default recovery disable flag.
        "--disable-model-recovery",
        dest="enable_model_recovery",
        action="store_false",
        help="Disable historical persisted-model recovery (default)",
    )
    parser.set_defaults(enable_model_recovery=False)  # Disable historical model recovery unless explicitly enabled.
    retention_group = parser.add_mutually_exclusive_group()
    retention_group.add_argument(
        '--keep-trained-models',
        dest='keep_trained_models',
        action='store_true',
        help='Retain completed classifier models for later inference or analysis',
    )
    retention_group.add_argument(
        '--discard-completed-models',
        dest='keep_trained_models',
        action='store_false',
        help='Avoid unnecessary completed classifier exports when no configured consumer needs them (default)',
    )
    parser.set_defaults(keep_trained_models=None)
    _register_cache_maintenance(parser)
    parser.add_argument(
        '--n-jobs',
        dest='n_jobs',
        type=int,
        default=None,
        help=(
            'Override evaluation.n_jobs for estimators that support parallel fitting (-1 uses all '
            'processors; 1 is memory-safe)'
        ),
    )
    parser.add_argument(
        '--feature-extraction-n-jobs',
        dest='feature_extraction_n_jobs',
        type=int,
        default=None,
        help=(
            'Override evaluation.feature_extraction_n_jobs for feature extraction/transformation stages '
            'such as PCA, not classifier training (-1 uses available CPUs; 1 is memory-safe)'
        ),
    )  # Add the independent feature extraction thread override
    parser.add_argument(
        '--feature-set-workers',
        dest='feature_set_workers',
        type=str,
        default=None,
        help=(
            'Persistent process counts by feature set, for example full=1,ga=1,pca=1,rfe=1,extra_trees=1;'
            ' only 0 or 1 is supported'
        ),
    )  # Add the persistent feature-set process override
    parser.add_argument(
        '--skip-combinations',
        '--skip-combination',  # Legacy alias for saved commands and recovery records.
        dest='skip_combination',
        action='append',
        default=None,
        help=(
            "Skip combinations by shell-quoted rule because '&' and '||' are shell operators; '&' means "
            "all terms match, '||' means either clause matches, missing dimensions are wildcards, "
            "augmentation uses 0-100 with 0 off, repeat option for multiple rules"
        ),
    )  # Add repeatable skip-rule CLI override.
    parser.add_argument(
        '--only-combination',
        dest='only_combination',
        action='append',
        default=None,
        help=(
            'Run only combinations matched by a shell-quoted rule using the same syntax as '
            '--skip-combinations; repeat for additional allowed combinations'
        ),
    )  # Add repeatable allowlist-rule CLI override.
    add_oom_recovery_arguments(parser)
    # Preserve absent-versus-explicit CLI semantics for pending runtime ordering
    pending_sort_group = parser.add_mutually_exclusive_group()
    pending_sort_group.add_argument(
        '--sort-pending-by-elapsed-time',
        dest='sort_pending_by_elapsed_time',
        action='store_true',
        help='Sort pending classifier combinations by historical elapsed_time_s within comparable groups',
    )  # Enable runtime-based pending queue ordering
    pending_sort_group.add_argument(
        '--no-sort-pending-by-elapsed-time',
        dest='sort_pending_by_elapsed_time',
        action='store_false',
        help='Disable runtime-based pending classifier ordering',
    )  # Disable runtime-based pending queue ordering
    for flag, choice, description in (
        ("--sort-pending-by-f1", "f1", "weighted F1"),
        ("--sort-pending-by-accuracy", "accuracy", "accuracy"),
        ("--sort-pending-by-metrics", "metrics", "weighted F1, then accuracy"),
    ):
        pending_sort_group.add_argument(
            flag,
            dest="pending_metric_sort",
            action="store_const",
            const=choice,
            help=f"Sort pending classifiers by current-run cached {description}",
        )
    pending_sort_group.add_argument(
        "--no-sort-pending-by-metrics",
        dest="pending_metric_sort",
        action="store_const",
        const="disabled",
        help="Disable pending metric ordering",
    )
    # Leave config.yaml in control when neither pending-sort flag is supplied
    parser.set_defaults(sort_pending_by_elapsed_time=None)
    _register_cache_counts(parser, validate_cached_rerun_count, validate_max_cached_experiments)
    register_workers(parser)
    parser.add_argument(
        '--experiment-runs',
        dest='experiment_runs',
        type=int,
        default=None,
        help='Total repeated runs required for every logical stacking experiment',
    )  # Add repeated-run CLI override
    parser.add_argument(
        '--training-progress-interval-minutes',
        dest='training_progress_interval_minutes',
        type=float,
        default=None,
        help='Training, prediction and waiting progress interval in positive finite minutes (default: 15)',
    )  # Add the minutes-based progress interval override
    parser.add_argument(
        '--low-memory',
        dest='low_memory',
        action='store_true',
        default=False,
        help='Enable low memory mode for pandas operations',
    )  # Add low memory mode CLI argument
    parser.add_argument(
        '--dataset-file-format',
        type=str,
        default=None,
        dest='dataset_file_format',
        help='File format for dataset files: arff, csv, parquet, txt',
    )  # Dataset file format CLI override
    parser.add_argument(
        '--augmentation-file-format',
        type=str,
        default=None,
        dest='augmentation_file_format',
        help='File format for augmentation files: arff, csv, parquet, txt',
    )  # Augmentation file format CLI override
    parser.add_argument(
        '--feature-sets',
        type=str,
        default=None,
        dest='feature_sets',
        help='Comma-separated feature set strategies to enable: full,pca,rfe,ga,extra_trees (overrides config toggles)',
    )  # Feature set strategies CLI override
    parser.add_argument(
        '--features',
        type=str,
        default=None,
        dest='explicit_features',
        help='Comma-separated explicit feature names',
    )  # Explicit feature list CLI override
    parser.add_argument(
        '--enable-memory-watcher',
        dest='enable_memory_watcher',
        action='store_true',
        default=None,
        help='Enable low-overhead memory watcher diagnostics',
    )  # Enable watcher diagnostics via CLI
    parser.add_argument(
        '--disable-memory-watcher',
        dest='enable_memory_watcher',
        action='store_false',
        help='Disable memory watcher diagnostics',
    )  # Disable watcher diagnostics via CLI
    parser.add_argument(
        '--memory-watch-interval-seconds',
        type=float,
        default=None,
        dest='memory_watch_interval_seconds',
        help='Memory watcher sampling interval in seconds',
    )  # Override watcher sampling interval
    parser.add_argument(
        '--memory-watch-threshold-percent',
        type=float,
        default=None,
        dest='memory_watch_threshold_percent',
        help='System memory pressure threshold percent',
    )  # Override watcher system threshold
    parser.add_argument(
        '--enable-memory-tracemalloc',
        dest='enable_memory_tracemalloc',
        action='store_true',
        default=False,
        help='Enable optional tracemalloc reports at selected phase boundaries',
    )  # Enable optional Python allocation reports


def resolve_cli_execution_mode(config, cli_args):
    """Apply the existing mode precedence consistently during preflight and execution."""
    if getattr(cli_args, "both", False):
        return "both"
    combined = getattr(cli_args, "combined_files_flag", None)
    if combined is None:
        combined = config.get("stacking", {}).get("combined_files_evaluation", True)
    return "combined_files" if combined else "separate_files"


def apply_execution_overrides(config, cli_args):
    """Apply execution, dataset, method and retention overrides."""
    if getattr(cli_args, "cache_recovery_only", None) is not None:
        config.setdefault("execution", {})["cache_recovery_only"] = bool(cli_args.cache_recovery_only)
    if getattr(cli_args, "cache_recovery_format", None) is not None:
        config.setdefault("execution", {})["cache_recovery_format"] = cli_args.cache_recovery_format
    if hasattr(cli_args, "verbose") and cli_args.verbose:  # Verbose flag
        config["execution"]["verbose"] = True
    if hasattr(cli_args, "skip_train") and cli_args.skip_train:  # Skip train flag
        config["execution"]["skip_train_if_model_exists"] = True
    if hasattr(cli_args, "csv") and cli_args.csv:  # CSV file override
        config["execution"]["csv_file"] = cli_args.csv
    if hasattr(cli_args, "enable_automl") and cli_args.enable_automl is not None:  # AutoML method toggle CLI override
        # Apply AutoML toggle override
        config.setdefault("stacking", {}).setdefault("methods", {})["automl"] = cli_args.enable_automl
    if hasattr(cli_args, "automl_trials") and cli_args.automl_trials is not None:  # AutoML trials
        config["automl"]["n_trials"] = cli_args.automl_trials
    if hasattr(cli_args, "automl_stacking_trials") and cli_args.automl_stacking_trials is not None:  # Stacking trials
        config["automl"]["stacking_trials"] = cli_args.automl_stacking_trials
    if hasattr(cli_args, "automl_timeout") and cli_args.automl_timeout is not None:  # AutoML timeout
        config["automl"]["timeout"] = cli_args.automl_timeout
    if hasattr(cli_args, "test_augmentation"):  # Test augmentation flag (explicit True or False)
        config["execution"]["test_data_augmentation"] = cli_args.test_augmentation
    if getattr(cli_args, "augmentation_selection", None) is not None:
        config.setdefault("stacking", {})["augmentation_selection"] = cli_args.augmentation_selection
    config["execution"]["execution_mode"] = resolve_cli_execution_mode(config, cli_args)

    if hasattr(cli_args, "top_n_features") and cli_args.top_n_features is not None:  # CLI override for top-N features
        if not isinstance(cli_args.top_n_features, int) or cli_args.top_n_features <= 0:  # Validate positive integer
            raise ValueError("--top-n-features must be an integer greater than 0")  # Raise for invalid value
        # Apply override to config
        config.setdefault("stacking", {})["top_n_features_heatmap"] = cli_args.top_n_features

    if hasattr(cli_args, "stacking_results_dir") and cli_args.stacking_results_dir:
        config.setdefault("stacking", {})["results_dir"] = cli_args.stacking_results_dir

    if hasattr(cli_args, "dataset_path") and cli_args.dataset_path is not None:  # Dataset path CLI override
        config["execution"]["dataset_path"] = cli_args.dataset_path  # Store CLI dataset path override

    # Augmentation method toggle CLI override
    if hasattr(cli_args, "enable_augmentation") and cli_args.enable_augmentation is not None:
        # Apply augmentation toggle override
        config.setdefault("stacking", {}).setdefault("methods", {})["augmentation"] = cli_args.enable_augmentation

    # Feature selection method toggle CLI override
    if hasattr(cli_args, "enable_feature_selection") and cli_args.enable_feature_selection is not None:
        # Apply feature selection toggle override
        config.setdefault("stacking", {}).setdefault("methods", {})[
            "feature_selection"
        ] = cli_args.enable_feature_selection

    # Hyperparameter optimization method toggle CLI override
    if hasattr(cli_args, "enable_hyperparameters") and cli_args.enable_hyperparameters is not None:
        # Apply hyperparameter optimization toggle override
        config.setdefault("stacking", {}).setdefault("methods", {})[
            "hyperparameter_optimization"
        ] = cli_args.enable_hyperparameters

    # Stacking classifier evaluation toggle CLI override
    if hasattr(cli_args, "enable_stacking") and cli_args.enable_stacking is not None:
        # Apply stacking toggle override
        config.setdefault("stacking", {}).setdefault("methods", {})["stacking"] = cli_args.enable_stacking

    if hasattr(cli_args, "stacking_only") and cli_args.stacking_only:  # Isolated stacking classifier CLI mode
        # Apply the stacking-only mode over file and default configuration.
        config.setdefault("stacking", {})["stacking_only"] = True
        config["stacking"]["automl_only"] = False  # Let the explicit CLI mode override an AutoML-only YAML setting.

    if hasattr(cli_args, "automl_only") and cli_args.automl_only:  # Isolated AutoML CLI mode
        # Apply the AutoML-only mode over file and default configuration.
        config.setdefault("stacking", {})["automl_only"] = True
        config["stacking"]["stacking_only"] = False  # Let the explicit CLI mode override a stacking-only YAML setting.

    # Explainability pipeline CLI override
    if hasattr(cli_args, "enable_explainability") and cli_args.enable_explainability is not None:
        # Apply explainability toggle without changing method-level settings
        config.setdefault("explainability", {})["enabled"] = cli_args.enable_explainability

    if getattr(cli_args, "keep_trained_models", None) is not None:
        config.setdefault("stacking", {})["keep_trained_models"] = cli_args.keep_trained_models
    if hasattr(cli_args, "enable_model_recovery"):  # Historical model recovery CLI state.
        config.setdefault("stacking", {})["model_recovery"] = bool(  # Apply default-off CLI control.
            cli_args.enable_model_recovery
        )


def apply_resource_and_cache_overrides(
    config,
    cli_args,
    validate_feature_extraction_n_jobs,
    validate_feature_set_workers,
    validate_cached_rerun_count,
    validate_experiment_runs,
    validate_training_progress_interval_minutes,
):
    """Apply profiling, resource and cache controls in legacy order."""
    gb_performance = config.setdefault("stacking", {}).setdefault("gradient_boosting_performance", {})
    if getattr(cli_args, "gb_profile_dir", None) is not None:
        gb_performance["profile_directory"] = cli_args.gb_profile_dir
    if getattr(cli_args, "gb_detailed_profile", None) is not None:
        gb_performance["detailed_profile"] = cli_args.gb_detailed_profile

    if hasattr(cli_args, "n_jobs") and cli_args.n_jobs is not None:  # Evaluation n_jobs CLI override
        if cli_args.n_jobs == 0:  # scikit-learn/joblib do not accept zero workers
            raise ValueError(
                "--n-jobs must be a non-zero integer; use -1 for all processors or 1 for memory-safe execution"
            )  # Raise explicit validation error
        # Apply n_jobs override to estimator construction config
        config.setdefault("evaluation", {})["n_jobs"] = cli_args.n_jobs

    # Feature extraction n_jobs CLI override.
    if hasattr(cli_args, "feature_extraction_n_jobs") and cli_args.feature_extraction_n_jobs is not None:
        # Validate the independent CLI value.
        validated_feature_extraction_n_jobs = validate_feature_extraction_n_jobs(
            cli_args.feature_extraction_n_jobs, "--feature-extraction-n-jobs"
        )
        # Apply the feature extraction override without changing classifier n_jobs.
        config.setdefault("evaluation", {})["feature_extraction_n_jobs"] = validated_feature_extraction_n_jobs

    # Persistent feature-set process CLI override
    if hasattr(cli_args, "feature_set_workers") and cli_args.feature_set_workers is not None:
        # Apply the validated CLI process mapping
        config.setdefault("evaluation", {})["feature_set_workers"] = validate_feature_set_workers(
            cli_args.feature_set_workers, "--feature-set-workers"
        )

    # Skip-combination CLI replacement override.
    if hasattr(cli_args, "skip_combination") and cli_args.skip_combination is not None:
        # Replace YAML skip rules when CLI supplies any rule.
        config.setdefault("stacking", {})["skip_combinations"] = list(cli_args.skip_combination)

    # Only-combination CLI replacement override.
    if hasattr(cli_args, "only_combination") and cli_args.only_combination is not None:
        # Replace YAML allowlist rules when CLI supplies any rule.
        config.setdefault("stacking", {})["only_combinations"] = list(cli_args.only_combination)

    apply_oom_cli_overrides(config, "stacking", cli_args)

    # Pending runtime sort CLI override
    if hasattr(cli_args, "sort_pending_by_elapsed_time") and cli_args.sort_pending_by_elapsed_time is not None:
        # Apply explicit CLI ordering preference over YAML
        config.setdefault("stacking", {})["sort_pending_by_elapsed_time"] = cli_args.sort_pending_by_elapsed_time

    # Cached rerun CLI override
    if hasattr(cli_args, "rerun_cached_experiments") and cli_args.rerun_cached_experiments is not None:
        # Apply explicit cache-driven rerun count
        config.setdefault("stacking", {})["rerun_cached_experiments"] = validate_cached_rerun_count(
            cli_args.rerun_cached_experiments
        )

    has_max_cli = hasattr(cli_args, "max_cached_experiments")  # Detect cached-run cap CLI attribute.
    has_max_cli = has_max_cli and cli_args.max_cached_experiments is not None  # Detect explicit cap value.
    if has_max_cli:  # Cached-run cap CLI override.
        # Validate cached-run cap.
        max_cached_count = validate_cached_rerun_count(cli_args.max_cached_experiments, "--max-cached-experiments")
        config.setdefault("stacking", {})["max_cached_experiments"] = max_cached_count  # Apply explicit cap.

    if hasattr(cli_args, "experiment_runs") and cli_args.experiment_runs is not None:  # Repeated-run CLI override
        # Apply the validated CLI-over-YAML run count.
        config.setdefault("stacking", {})["experiment_runs"] = validate_experiment_runs(
            cli_args.experiment_runs, "--experiment-runs"
        )

    # Training progress interval CLI override
    if (
        hasattr(cli_args, "training_progress_interval_minutes")
        and cli_args.training_progress_interval_minutes is not None
    ):
        # Apply the validated CLI-over-YAML interval.
        config.setdefault("evaluation", {})["training_progress_interval_minutes"] = (
            validate_training_progress_interval_minutes(
                cli_args.training_progress_interval_minutes, "--training-progress-interval-minutes"
            )
        )


def apply_feature_and_memory_overrides(config, cli_args):
    """Apply file format, feature selection and memory diagnostics overrides."""
    if hasattr(cli_args, "low_memory") and cli_args.low_memory:  # Low memory CLI override
        config["execution"]["low_memory"] = True  # Apply low memory override to config

    # Dataset file format CLI override
    if hasattr(cli_args, "dataset_file_format") and cli_args.dataset_file_format is not None:
        # Apply dataset file format override to config
        config.setdefault("stacking", {})["dataset_file_format"] = cli_args.dataset_file_format

    # Augmentation file format CLI override
    if hasattr(cli_args, "augmentation_file_format") and cli_args.augmentation_file_format is not None:
        # Apply augmentation file format override to config
        config.setdefault("stacking", {})["augmentation_file_format"] = cli_args.augmentation_file_format

    if hasattr(cli_args, "feature_sets") and cli_args.feature_sets is not None:  # Feature set strategies CLI override
        allowed = {"full", "pca", "rfe", "ga", "extra_trees"}  # Valid strategy identifier names
        # Parse and normalize comma-separated strategy names
        strategies = {s.strip().lower() for s in cli_args.feature_sets.split(",") if s.strip()}
        invalid = strategies - allowed  # Identify any unrecognized strategy names
        if invalid:  # If any invalid strategy names were provided
            # Raise with explicit invalid name details
            raise ValueError(f"Invalid --feature-sets values: {invalid}. Valid options are: {allowed}")
        # Access or create feature_sets_config section
        fsc = config.setdefault("stacking", {}).setdefault("feature_sets_config", {})
        fsc["use_full"] = "full" in strategies  # Set full features toggle from parsed strategies
        fsc["use_pca"] = "pca" in strategies  # Set PCA toggle from parsed strategies
        fsc["use_rfe"] = "rfe" in strategies  # Set RFE toggle from parsed strategies
        fsc["use_ga"] = "ga" in strategies  # Set GA toggle from parsed strategies
        fsc["use_extra_trees"] = "extra_trees" in strategies  # Set Extra Trees toggle from parsed strategies

    # Explicit features CLI override
    if hasattr(cli_args, "explicit_features") and cli_args.explicit_features is not None:
        # Parse and strip comma-separated feature names
        explicit_list = [f.strip() for f in cli_args.explicit_features.split(",") if f.strip()]
        if not explicit_list:  # If the parsed list is empty after stripping whitespace
            # Raise with clear error message
            raise ValueError("--features must provide at least one non-empty feature name")
        # Store parsed explicit feature list in config
        config.setdefault("stacking", {}).setdefault("feature_sets_config", {})["explicit_features"] = explicit_list

    # Memory watcher CLI toggle
    if hasattr(cli_args, "enable_memory_watcher") and cli_args.enable_memory_watcher is not None:
        # Apply watcher enabled override
        config.setdefault("memory_watcher", {})["enabled"] = cli_args.enable_memory_watcher

    # Memory watcher interval CLI override
    if hasattr(cli_args, "memory_watch_interval_seconds") and cli_args.memory_watch_interval_seconds is not None:
        # Apply watcher interval override
        config.setdefault("memory_watcher", {})["sample_interval_seconds"] = cli_args.memory_watch_interval_seconds

    # Memory watcher threshold CLI override
    if hasattr(cli_args, "memory_watch_threshold_percent") and cli_args.memory_watch_threshold_percent is not None:
        # Apply watcher system threshold override
        config.setdefault("memory_watcher", {})[
            "system_memory_threshold_percent"
        ] = cli_args.memory_watch_threshold_percent

    # Optional tracemalloc CLI toggle
    if hasattr(cli_args, "enable_memory_tracemalloc") and cli_args.enable_memory_tracemalloc:
        # Enable optional Python allocation reports
        config.setdefault("memory_watcher", {})["capture_tracemalloc"] = True


def validate_training_progress_interval_minutes(value, source, *, math):
    """
    Validate a minutes-based training-progress interval.

    :param value: Configured interval in minutes.
    :param source: User-facing setting name used in validation errors.
    :return: Validated finite positive interval in minutes.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):  # Require a genuine YAML or CLI numeric value.
        # Reject empty, textual, and boolean values clearly.
        raise ValueError(f"{source} must be a positive finite number of minutes")
    resolved = float(value)  # Normalize accepted numeric scalar types once.
    if not math.isfinite(resolved) or resolved <= 0:  # Reject zero, negatives, NaN, and infinities.
        # Identify the invalid option or configuration key.
        raise ValueError(f"{source} must be a positive finite number of minutes")
    return resolved  # Return the validated minutes value without converting units here.


def validate_experiment_runs(value, source):
    """
    Validate repeated stacking experiment run count.

    :param value: Configured repeated-run count.
    :param source: User-facing setting name used in validation errors.
    :return: Validated run count.
    """

    if isinstance(value, bool) or not isinstance(value, int):  # Require a real integer value.
        # Reject booleans, floats, and strings.
        raise ValueError(f"{source} must be an integer greater than or equal to 1")
    if value < 1:  # Reject zero and negative run counts.
        # Match existing configuration error style.
        raise ValueError(f"{source} must be an integer greater than or equal to 1")
    return value  # Return the validated run count.


def validate_feature_set_workers(value, source, *, FEATURE_SET_WORKER_KEYS):
    """
    Normalize persistent feature-set process counts.

    :param value: Mapping or comma-separated feature-set worker specification.
    :param source: User-facing setting name used in validation errors.
    :return: Dictionary containing validated Full, GA, PCA, RFE, and Extra Trees process counts.
    """

    if value is None:  # Preserve disabled sequential execution when no setting is supplied
        return {key: 0 for key in FEATURE_SET_WORKER_KEYS}  # Return the complete disabled mapping
    if isinstance(value, str):  # Parse the CLI comma-separated representation
        # Normalize non-empty key-value entries
        entries = [entry.strip() for entry in value.split(",") if entry.strip()]
        if not entries:  # Reject an empty CLI specification
            # Raise a descriptive empty-value error
            raise ValueError(f"{source} must contain full, ga, pca, rfe, or extra_trees assignments")
        parsed_value = {}  # Accumulate parsed CLI assignments
        for entry in entries:  # Parse every requested feature-set count
            if entry.count("=") != 1:  # Require one unambiguous key-value separator
                raise ValueError(f"Invalid {source} entry: {entry}")  # Reject malformed CLI syntax
            # Normalize one feature-set assignment
            key, count_text = (part.strip().lower() for part in entry.split("=", 1))
            if key in parsed_value:  # Reject duplicate feature-set assignments
                raise ValueError(f"Duplicate {source} entry for {key}")  # Prevent last-writer ambiguity
            try:  # Convert the textual count without accepting floats
                parsed_value[key] = int(count_text)  # Store the parsed integer count
            except (TypeError, ValueError):  # Reject non-integer process counts
                raise ValueError(f"{source}.{key} must be 0 or 1")  # Raise the supported-count contract
    elif isinstance(value, dict):  # Accept YAML and programmatic mappings
        parsed_value = dict(value)  # Copy caller-owned configuration before normalization
    else:  # Reject unsupported configuration representations
        # Raise the accepted representation contract
        raise ValueError(f"{source} must be a mapping or comma-separated assignments")
    # Identify unsupported feature-set identities
    unknown_keys = {str(key).strip().lower() for key in parsed_value} - set(FEATURE_SET_WORKER_KEYS)
    if unknown_keys:  # Reject unknown identities instead of silently ignoring them
        raise ValueError(f"Invalid {source} feature sets: {sorted(unknown_keys)}")  # Report every unsupported identity
    normalized = {key: 0 for key in FEATURE_SET_WORKER_KEYS}  # Start with explicit sequential fallbacks
    for raw_key, raw_count in parsed_value.items():  # Validate every configured process count
        key = str(raw_key).strip().lower()  # Normalize the mapping key
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):  # Require genuine integer counts
            # Reject booleans, floats, and strings from YAML mappings
            raise ValueError(f"{source}.{key} must be 0 or 1")
        if raw_count > 1:  # Reject unsupported multiple workers per feature set explicitly
            # Prevent false multi-worker claims
            raise ValueError(f"{source}.{key} values greater than 1 are not safely supported")
        if raw_count < 0:  # Reject negative process counts
            raise ValueError(f"{source}.{key} must be 0 or 1")  # Raise the supported-count contract
        normalized[key] = raw_count  # Store the validated zero-or-one count
    return normalized  # Return the complete normalized mapping


def apply_stacking_only_mode(config):
    """
    Apply the isolated stacking classifier execution settings.

    :param config: Merged stacking pipeline configuration.
    :return: Configuration restricted to stacking classifier evaluation when requested.
    """

    stacking_config = config.setdefault("stacking", {})  # Resolve the stacking section once for mode normalization.
    if not stacking_config.get("stacking_only", False):  # Preserve normal pipeline behavior when the mode is inactive.
        return config  # Return the unchanged merged configuration.
    # Disable every optional pipeline stage and force stacking evaluation.
    stacking_config.setdefault("methods", {}).update(
        {
            "augmentation": False,
            "automl": False,
            "feature_selection": False,
            "hyperparameter_optimization": False,
            "stacking": True,
        }
    )
    # Restrict evaluation to the unmodified full feature set.
    stacking_config.setdefault("feature_sets_config", {}).update(
        {
            "use_full": True,
            "use_pca": False,
            "use_rfe": False,
            "use_ga": False,
            "use_extra_trees": False,
            "explicit_features": [],
        }
    )
    # Prevent augmented test evaluation in isolated stacking mode.
    config.setdefault("execution", {})["test_data_augmentation"] = False
    # Prevent explainability work after the requested classifier evaluation.
    config.setdefault("explainability", {})["enabled"] = False
    # Prevent an additional watcher process in isolated stacking mode.
    config.setdefault("memory_watcher", {})["enabled"] = False
    return config  # Return the normalized isolated stacking configuration.


def apply_automl_only_mode(config):
    """
    Apply the isolated AutoML execution settings.

    :param config: Merged stacking pipeline configuration.
    :return: Configuration restricted to the AutoML pipeline when requested.
    """

    stacking_config = config.setdefault("stacking", {})  # Resolve the stacking section once for mode normalization.
    if not stacking_config.get("automl_only", False):  # Preserve normal pipeline behavior when the mode is inactive.
        return config  # Return the unchanged merged configuration.
    if stacking_config.get("stacking_only", False):  # Reject contradictory config.yaml mode selection.
        # Require one isolated execution path.
        raise ValueError("stacking.stacking_only and stacking.automl_only cannot both be true")
    # Disable the regular grid and retain only AutoML.
    stacking_config.setdefault("methods", {}).update(
        {
            "augmentation": False,
            "automl": True,
            "feature_selection": False,
            "hyperparameter_optimization": False,
            "stacking": False,
        }
    )
    # Prevent augmented test evaluation in isolated AutoML mode.
    config.setdefault("execution", {})["test_data_augmentation"] = False
    config.setdefault("explainability", {})["enabled"] = False  # Prevent regular classifier explainability work.
    # Prevent an additional watcher process in isolated AutoML mode.
    config.setdefault("memory_watcher", {})["enabled"] = False
    return config  # Return the normalized isolated AutoML configuration.


def build_cli_parser(
    parser_factory,
    validate_gradient_training_workers,
    validate_gradient_prediction_rows,
    validate_rf_prediction_workers,
    validate_cached_rerun_count,
    validate_max_cached_experiments,
):
    """Return a fresh Stacking parser with the supplied converters without reading arguments or running validators."""
    parser = parser_factory(
        description=(
            "Run stacking classifier evaluation pipeline with optional AutoML and data augmentation testing."
        )
    )  # Create argument parser
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml file")
    parser.add_argument(
        "--gb-profile-dir",
        default=None,
        help="Opt-in Gradient Boosting profile directory outside experiment caches",
    )
    parser.add_argument(
        "--gb-detailed-profile", action="store_true", default=None, help="Enable diagnostic cProfile for GB fits"
    )
    parser.add_argument(
        "--gb-training-workers",
        type=validate_gradient_training_workers,
        default=None,
        help="Exact multiclass GB tree worker cap: auto (default), 0/1 native, 2-4 explicit cap",
    )
    parser.add_argument(
        "--gb-prediction-block-rows",
        type=validate_gradient_prediction_rows,
        default=None,
        help="Serial GB inference: auto (default, eligible cache-sized blocks), positive row count, or 0 (native)",
    )
    parser.add_argument(
        "--rf-prediction-workers",
        type=validate_rf_prediction_workers,
        default=None,
        help=(
            "Random Forest inference worker cap: auto (default, up to 4), 0/1 native, 2-8 resource-admitted cap;"
            " does not change fitting"
        ),
    )
    rf_profile_group = parser.add_mutually_exclusive_group()
    rf_profile_group.add_argument(
        "--rf-profile",
        dest="rf_profile",
        action="store_true",
        help="Log Random Forest inference admission and timing",
    )
    rf_profile_group.add_argument(
        "--no-rf-profile",
        dest="rf_profile",
        action="store_false",
        help="Disable Random Forest inference diagnostics",
    )
    parser.set_defaults(rf_profile=None)
    parser.add_argument(
        "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
    )  # Allow concurrent runs to have distinct operating-system identities.
    register_pipeline_options(parser, validate_cached_rerun_count, validate_max_cached_experiments)
    return parser
