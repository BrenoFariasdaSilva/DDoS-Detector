"""Stacking CLI registration and ordered configuration override stages.

Keep the original argument defaults, precedence and validation order.
"""


def register_pipeline_options(parser, validate_cached_rerun_count, validate_max_cached_experiments):
    """Register pipeline, feature, cache, and memory options in legacy order."""
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--skip-train-if-model-exists", dest="skip_train", action="store_true", help="Load existing models instead of retraining")
    parser.add_argument("--csv", type=str, default=None, help="Path to specific CSV file to process")
    parser.add_argument("--dataset-path", type=str, default=None, help="Path to a dataset directory or single CSV file to process")
    parser.add_argument("--enable-automl", dest="enable_automl", action="store_true", default=None, help="Enable AutoML pipeline method toggle")  # Enable AutoML via CLI
    parser.add_argument("--disable-automl", dest="enable_automl", action="store_false", help="Disable AutoML pipeline method toggle")  # Disable AutoML via CLI
    parser.add_argument("--automl-trials", type=int, default=None, help="Number of AutoML trials")
    parser.add_argument("--automl-stacking-trials", type=int, default=None, help="Number of stacking trials")
    parser.add_argument("--automl-timeout", type=int, default=None, help="AutoML timeout in seconds")
    parser.add_argument("--test-augmentation", action="store_true", help="Enable data augmentation testing")
    parser.add_argument("--no-test-augmentation", dest="test_augmentation", action="store_false", help="Disable data augmentation testing")
    parser.add_argument("--combined-files", dest="combined_files_flag", action="store_true", default=None, help="Enable combined files evaluation mode (directory-based batch processing)")  # Sets combined files evaluation mode
    parser.add_argument("--separate-files", dest="combined_files_flag", action="store_false", help="Enable separate files evaluation mode (single-file processing)")  # Sets separate files evaluation mode
    parser.add_argument("--both", action="store_true", help="Run both separate_files and combined_files pipelines sequentially")  # Runs both modes in sequence
    parser.add_argument("--stacking-results-dir", type=str, default=None, help="Directory to save stacking results (relative to dataset root)")
    parser.add_argument("--top-n-features", dest="top_n_features", type=int, default=None, help="Number of top features to show in heatmap (overrides config)")
    parser.add_argument("--enable-augmentation", dest="enable_augmentation", action="store_true", default=None, help="Enable data augmentation method toggle")
    parser.add_argument("--disable-augmentation", dest="enable_augmentation", action="store_false", help="Disable data augmentation method toggle")
    parser.add_argument("--enable-feature-selection", dest="enable_feature_selection", action="store_true", default=None, help="Enable feature selection method toggle")
    parser.add_argument("--disable-feature-selection", dest="enable_feature_selection", action="store_false", help="Disable feature selection method toggle")
    parser.add_argument("--enable-hyperparameters", dest="enable_hyperparameters", action="store_true", default=None, help="Enable hyperparameter optimization method toggle")
    parser.add_argument("--disable-hyperparameters", dest="enable_hyperparameters", action="store_false", help="Disable hyperparameter optimization method toggle")
    parser.add_argument("--enable-stacking", dest="enable_stacking", action="store_true", default=None, help="Enable stacking classifier evaluation")
    parser.add_argument("--disable-stacking", dest="enable_stacking", action="store_false", help="Disable stacking classifier evaluation")
    isolated_mode_group = parser.add_mutually_exclusive_group()  # Prevent two isolated pipeline modes from being requested together.
    isolated_mode_group.add_argument("--stacking-only", action="store_true", default=None, help="Run only StackingClassifier with full features and default hyperparameters")  # Select the isolated stacking-classifier pipeline.
    isolated_mode_group.add_argument("--automl-only", action="store_true", default=None, help="Run only the AutoML pipeline without the regular classifier grid")  # Select the isolated AutoML pipeline.
    explainability_group = parser.add_mutually_exclusive_group()  # Prevent contradictory explainability overrides in one invocation.
    explainability_group.add_argument("--enable-explainability", dest="enable_explainability", action="store_true", help="Enable model explainability (overrides config)")  # Force the explainability pipeline on from the CLI.
    explainability_group.add_argument("--disable-explainability", dest="enable_explainability", action="store_false", help="Disable model explainability (overrides config)")  # Force the explainability pipeline off from the CLI.
    parser.set_defaults(enable_explainability=None)  # Preserve the YAML/default setting when neither explainability flag is provided.
    model_recovery_group = parser.add_mutually_exclusive_group()  # Prevent contradictory recovery overrides.
    model_recovery_group.add_argument(  # Add the explicit historical recovery enable flag.
        "--enable-model-recovery", dest="enable_model_recovery", action="store_true",
        help="Enable historical persisted-model recovery for missing recoverable metrics and artifacts",
    )
    model_recovery_group.add_argument(  # Add the explicit default recovery disable flag.
        "--disable-model-recovery", dest="enable_model_recovery", action="store_false",
        help="Disable historical persisted-model recovery (default)",
    )
    parser.set_defaults(enable_model_recovery=False)  # Disable historical model recovery unless explicitly enabled.
    retention_group = parser.add_mutually_exclusive_group()
    retention_group.add_argument("--keep-trained-models", dest="keep_trained_models", action="store_true", help="Retain completed classifier models for later inference or analysis")
    retention_group.add_argument("--discard-completed-models", dest="keep_trained_models", action="store_false", help="Avoid unnecessary completed classifier exports when no configured consumer needs them (default)")
    parser.set_defaults(keep_trained_models=None)
    parser.add_argument("--prune-completed-models", choices=("preview", "apply"), default=None, help="Offline maintenance only: preview or delete verified completed classifier binaries for one explicit --dataset-path; stop all other jobs first")
    parser.add_argument("--n-jobs", dest="n_jobs", type=int, default=None, help="Override evaluation.n_jobs for estimators that support parallel fitting (-1 uses all processors; 1 is memory-safe)",)
    parser.add_argument("--feature-extraction-n-jobs", dest="feature_extraction_n_jobs", type=int, default=None, help="Override evaluation.feature_extraction_n_jobs for feature extraction/transformation stages such as PCA, not classifier training (-1 uses available CPUs; 1 is memory-safe)")  # Add the independent feature extraction thread override
    parser.add_argument("--feature-set-workers", dest="feature_set_workers", type=str, default=None, help="Persistent process counts by feature set, for example full=1,ga=1,pca=1,rfe=1,extra_trees=1; only 0 or 1 is supported")  # Add the persistent feature-set process override
    parser.add_argument("--skip-combination", dest="skip_combination", action="append", default=None, help="Skip combinations by shell-quoted rule because '&' and '||' are shell operators; '&' means all terms match, '||' means either clause matches, missing dimensions are wildcards, augmentation uses 0-100 with 0 off, repeat option for multiple rules")  # Add repeatable skip-rule CLI override.
    parser.add_argument("--only-combination", dest="only_combination", action="append", default=None, help="Run only combinations matched by a shell-quoted rule using the same syntax as --skip-combination; repeat for additional allowed combinations")  # Add repeatable allowlist-rule CLI override.
    oom_restart_group = parser.add_mutually_exclusive_group()  # Prevent contradictory OOM restart overrides.
    oom_restart_group.add_argument("--auto-restart-on-oom", dest="auto_restart_on_oom", action="store_true", help="Enable automatic exact-skip restart after confirmed persistent-worker OOM")  # Enable OOM restart recovery.
    oom_restart_group.add_argument("--no-auto-restart-on-oom", dest="auto_restart_on_oom", action="store_false", help="Disable automatic exact-skip restart after confirmed persistent-worker OOM")  # Disable OOM restart recovery.
    parser.set_defaults(auto_restart_on_oom=None)  # Preserve YAML/default when neither OOM restart flag is supplied.
    pending_sort_group = parser.add_mutually_exclusive_group()  # Preserve absent-versus-explicit CLI semantics for pending runtime ordering
    pending_sort_group.add_argument("--sort-pending-by-elapsed-time", dest="sort_pending_by_elapsed_time", action="store_true", help="Sort pending classifier combinations by historical elapsed_time_s within comparable groups")  # Enable runtime-based pending queue ordering
    pending_sort_group.add_argument("--no-sort-pending-by-elapsed-time", dest="sort_pending_by_elapsed_time", action="store_false", help="Disable runtime-based pending classifier ordering")  # Disable runtime-based pending queue ordering
    parser.set_defaults(sort_pending_by_elapsed_time=None)  # Leave config.yaml in control when neither pending-sort flag is supplied
    parser.add_argument(  # Add read-only cache-driven rerun count.
        "--rerun-cached-experiments",  # Define cached rerun CLI flag.
        dest="rerun_cached_experiments",  # Store rerun count on parsed args.
        nargs="?",  # Accept optional count after the flag.
        const=1,  # Default to one rerun when flag has no count.
        default=None,  # Keep normal behavior when flag is absent.
        type=validate_cached_rerun_count,  # Validate positive integer input.
        help=(  # Describe rerun count behavior.
            "Ensure cached experiments have every run from 1 through requested total, "  # Describe target coverage.
            "ordered by descending cached F1 score"  # Describe target ordering.
        ),  # Finish cached rerun help text.
    )  # Register cached rerun CLI argument.
    parser.add_argument(  # Add cached-run maximum for rerun mode.
        "--max-cached-experiments",  # Define cached-run maximum CLI flag.
        dest="max_cached_experiments",  # Store maximum on parsed args.
        type=validate_max_cached_experiments,  # Validate positive maximum input.
        default=None,  # Keep unlimited cached runs when absent.
        help="Maximum total logical cached result runs allowed in cached rerun mode",  # Explain scope.
    )  # Register cached-run maximum CLI argument.
    parser.add_argument("--experiment-runs", dest="experiment_runs", type=int, default=None, help="Total repeated runs required for every logical stacking experiment")  # Add repeated-run CLI override
    parser.add_argument("--training-progress-interval-minutes", dest="training_progress_interval_minutes", type=float, default=None, help="Recurring classifier training-progress interval in positive finite minutes (default: 15)")  # Add the minutes-based progress interval override
    parser.add_argument("--low-memory", dest="low_memory", action="store_true", default=False, help="Enable low memory mode for pandas operations")  # Add low memory mode CLI argument
    parser.add_argument("--dataset-file-format", type=str, default=None, dest="dataset_file_format", help="File format for dataset files: arff, csv, parquet, txt")  # Dataset file format CLI override
    parser.add_argument("--augmentation-file-format", type=str, default=None, dest="augmentation_file_format", help="File format for augmentation files: arff, csv, parquet, txt")  # Augmentation file format CLI override
    parser.add_argument("--feature-sets", type=str, default=None, dest="feature_sets", help="Comma-separated feature set strategies to enable: full,pca,rfe,ga,extra_trees (overrides config toggles)")  # Feature set strategies CLI override
    parser.add_argument("--features", type=str, default=None, dest="explicit_features", help="Comma-separated explicit feature names")  # Explicit feature list CLI override
    parser.add_argument("--enable-memory-watcher", dest="enable_memory_watcher", action="store_true", default=None, help="Enable low-overhead memory watcher diagnostics")  # Enable watcher diagnostics via CLI
    parser.add_argument("--disable-memory-watcher", dest="enable_memory_watcher", action="store_false", help="Disable memory watcher diagnostics")  # Disable watcher diagnostics via CLI
    parser.add_argument("--memory-watch-interval-seconds", type=float, default=None, dest="memory_watch_interval_seconds", help="Memory watcher sampling interval in seconds")  # Override watcher sampling interval
    parser.add_argument("--memory-watch-threshold-percent", type=float, default=None, dest="memory_watch_threshold_percent", help="System memory pressure threshold percent")  # Override watcher system threshold
    parser.add_argument("--enable-memory-tracemalloc", dest="enable_memory_tracemalloc", action="store_true", default=False, help="Enable optional tracemalloc reports at selected phase boundaries")  # Enable optional Python allocation reports


def apply_execution_overrides(config, cli_args):
    """Apply execution, dataset, method and retention overrides."""
    if hasattr(cli_args, "verbose") and cli_args.verbose:  # Verbose flag
        config["execution"]["verbose"] = True
    if hasattr(cli_args, "skip_train") and cli_args.skip_train:  # Skip train flag
        config["execution"]["skip_train_if_model_exists"] = True
    if hasattr(cli_args, "csv") and cli_args.csv:  # CSV file override
        config["execution"]["csv_file"] = cli_args.csv
    if hasattr(cli_args, "enable_automl") and cli_args.enable_automl is not None:  # AutoML method toggle CLI override
        config.setdefault("stacking", {}).setdefault("methods", {})["automl"] = cli_args.enable_automl  # Apply AutoML toggle override
    if hasattr(cli_args, "automl_trials") and cli_args.automl_trials is not None:  # AutoML trials
        config["automl"]["n_trials"] = cli_args.automl_trials
    if hasattr(cli_args, "automl_stacking_trials") and cli_args.automl_stacking_trials is not None:  # Stacking trials
        config["automl"]["stacking_trials"] = cli_args.automl_stacking_trials
    if hasattr(cli_args, "automl_timeout") and cli_args.automl_timeout is not None:  # AutoML timeout
        config["automl"]["timeout"] = cli_args.automl_timeout
    if hasattr(cli_args, "test_augmentation"):  # Test augmentation flag (explicit True or False)
        config["execution"]["test_data_augmentation"] = cli_args.test_augmentation
    if hasattr(cli_args, "both") and cli_args.both:  # Both mode flag takes precedence
        config["execution"]["execution_mode"] = "both"
    else:
        cfg_combined_files = config.get("stacking", {}).get("combined_files_evaluation", True)  # Read combined_files_evaluation from stacking config (config.yaml), defaulting to True
        if hasattr(cli_args, "combined_files_flag") and cli_args.combined_files_flag is not None:  # CLI explicitly set (--combined-files or --separate-files)
            effective_combined_files = cli_args.combined_files_flag  # CLI overrides config.yaml
        else:
            effective_combined_files = cfg_combined_files  # Fall back to config.yaml value
        config["execution"]["execution_mode"] = "combined_files" if effective_combined_files else "separate_files"  # Map boolean flag to execution_mode string

    if hasattr(cli_args, "top_n_features") and cli_args.top_n_features is not None:  # CLI override for top-N features
        if not isinstance(cli_args.top_n_features, int) or cli_args.top_n_features <= 0:  # Validate positive integer
            raise ValueError("--top-n-features must be an integer greater than 0")  # Raise for invalid value
        config.setdefault("stacking", {})["top_n_features_heatmap"] = cli_args.top_n_features  # Apply override to config

    if hasattr(cli_args, "stacking_results_dir") and cli_args.stacking_results_dir:
        config.setdefault("stacking", {})["results_dir"] = cli_args.stacking_results_dir

    if hasattr(cli_args, "dataset_path") and cli_args.dataset_path is not None:  # Dataset path CLI override
        config["execution"]["dataset_path"] = cli_args.dataset_path  # Store CLI dataset path override

    if hasattr(cli_args, "enable_augmentation") and cli_args.enable_augmentation is not None:  # Augmentation method toggle CLI override
        config.setdefault("stacking", {}).setdefault("methods", {})["augmentation"] = cli_args.enable_augmentation  # Apply augmentation toggle override

    if hasattr(cli_args, "enable_feature_selection") and cli_args.enable_feature_selection is not None:  # Feature selection method toggle CLI override
        config.setdefault("stacking", {}).setdefault("methods", {})["feature_selection"] = cli_args.enable_feature_selection  # Apply feature selection toggle override

    if hasattr(cli_args, "enable_hyperparameters") and cli_args.enable_hyperparameters is not None:  # Hyperparameter optimization method toggle CLI override
        config.setdefault("stacking", {}).setdefault("methods", {})["hyperparameter_optimization"] = cli_args.enable_hyperparameters  # Apply hyperparameter optimization toggle override

    if hasattr(cli_args, "enable_stacking") and cli_args.enable_stacking is not None:  # Stacking classifier evaluation toggle CLI override
        config.setdefault("stacking", {}).setdefault("methods", {})["stacking"] = cli_args.enable_stacking  # Apply stacking toggle override

    if hasattr(cli_args, "stacking_only") and cli_args.stacking_only:  # Isolated stacking classifier CLI mode
        config.setdefault("stacking", {})["stacking_only"] = True  # Apply the stacking-only mode over file and default configuration.
        config["stacking"]["automl_only"] = False  # Let the explicit CLI mode override an AutoML-only YAML setting.

    if hasattr(cli_args, "automl_only") and cli_args.automl_only:  # Isolated AutoML CLI mode
        config.setdefault("stacking", {})["automl_only"] = True  # Apply the AutoML-only mode over file and default configuration.
        config["stacking"]["stacking_only"] = False  # Let the explicit CLI mode override a stacking-only YAML setting.

    if hasattr(cli_args, "enable_explainability") and cli_args.enable_explainability is not None:  # Explainability pipeline CLI override
        config.setdefault("explainability", {})["enabled"] = cli_args.enable_explainability  # Apply explainability toggle without changing method-level settings

    if getattr(cli_args, "keep_trained_models", None) is not None:
        config.setdefault("stacking", {})["keep_trained_models"] = cli_args.keep_trained_models
    if hasattr(cli_args, "enable_model_recovery"):  # Historical model recovery CLI state.
        config.setdefault("stacking", {})["model_recovery"] = bool(  # Apply default-off CLI control.
            cli_args.enable_model_recovery
        )


def apply_resource_and_cache_overrides(config, cli_args, validate_feature_extraction_n_jobs, validate_feature_set_workers, validate_cached_rerun_count, validate_experiment_runs, validate_training_progress_interval_minutes):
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
        config.setdefault("evaluation", {})["n_jobs"] = cli_args.n_jobs  # Apply n_jobs override to estimator construction config

    if hasattr(cli_args, "feature_extraction_n_jobs") and cli_args.feature_extraction_n_jobs is not None:  # Feature extraction n_jobs CLI override.
        validated_feature_extraction_n_jobs = validate_feature_extraction_n_jobs(cli_args.feature_extraction_n_jobs, "--feature-extraction-n-jobs")  # Validate the independent CLI value.
        config.setdefault("evaluation", {})["feature_extraction_n_jobs"] = validated_feature_extraction_n_jobs  # Apply the feature extraction override without changing classifier n_jobs.

    if hasattr(cli_args, "feature_set_workers") and cli_args.feature_set_workers is not None:  # Persistent feature-set process CLI override
        config.setdefault("evaluation", {})["feature_set_workers"] = validate_feature_set_workers(cli_args.feature_set_workers, "--feature-set-workers")  # Apply the validated CLI process mapping

    if hasattr(cli_args, "skip_combination") and cli_args.skip_combination is not None:  # Skip-combination CLI replacement override.
        config.setdefault("stacking", {})["skip_combinations"] = list(cli_args.skip_combination)  # Replace YAML skip rules when CLI supplies any rule.

    if hasattr(cli_args, "only_combination") and cli_args.only_combination is not None:  # Only-combination CLI replacement override.
        config.setdefault("stacking", {})["only_combinations"] = list(cli_args.only_combination)  # Replace YAML allowlist rules when CLI supplies any rule.

    if hasattr(cli_args, "auto_restart_on_oom") and cli_args.auto_restart_on_oom is not None:  # OOM restart CLI override.
        config.setdefault("stacking", {})["auto_restart_on_oom"] = bool(cli_args.auto_restart_on_oom)  # Apply CLI OOM restart setting.

    if hasattr(cli_args, "sort_pending_by_elapsed_time") and cli_args.sort_pending_by_elapsed_time is not None:  # Pending runtime sort CLI override
        config.setdefault("stacking", {})["sort_pending_by_elapsed_time"] = cli_args.sort_pending_by_elapsed_time  # Apply explicit CLI ordering preference over YAML

    if hasattr(cli_args, "rerun_cached_experiments") and cli_args.rerun_cached_experiments is not None:  # Cached rerun CLI override
        config.setdefault("stacking", {})["rerun_cached_experiments"] = validate_cached_rerun_count(cli_args.rerun_cached_experiments)  # Apply explicit cache-driven rerun count

    has_max_cli = hasattr(cli_args, "max_cached_experiments")  # Detect cached-run cap CLI attribute.
    has_max_cli = has_max_cli and cli_args.max_cached_experiments is not None  # Detect explicit cap value.
    if has_max_cli:  # Cached-run cap CLI override.
        max_cached_count = validate_cached_rerun_count(cli_args.max_cached_experiments, "--max-cached-experiments")  # Validate cached-run cap.
        config.setdefault("stacking", {})["max_cached_experiments"] = max_cached_count  # Apply explicit cap.

    if hasattr(cli_args, "experiment_runs") and cli_args.experiment_runs is not None:  # Repeated-run CLI override
        config.setdefault("stacking", {})["experiment_runs"] = validate_experiment_runs(cli_args.experiment_runs, "--experiment-runs")  # Apply the validated CLI-over-YAML run count.

    if hasattr(cli_args, "training_progress_interval_minutes") and cli_args.training_progress_interval_minutes is not None:  # Training progress interval CLI override
        config.setdefault("evaluation", {})["training_progress_interval_minutes"] = validate_training_progress_interval_minutes(cli_args.training_progress_interval_minutes, "--training-progress-interval-minutes")  # Apply the validated CLI-over-YAML interval.


def apply_feature_and_memory_overrides(config, cli_args):
    """Apply file format, feature selection and memory diagnostics overrides."""
    if hasattr(cli_args, "low_memory") and cli_args.low_memory:  # Low memory CLI override
        config["execution"]["low_memory"] = True  # Apply low memory override to config

    if hasattr(cli_args, "dataset_file_format") and cli_args.dataset_file_format is not None:  # Dataset file format CLI override
        config.setdefault("stacking", {})["dataset_file_format"] = cli_args.dataset_file_format  # Apply dataset file format override to config

    if hasattr(cli_args, "augmentation_file_format") and cli_args.augmentation_file_format is not None:  # Augmentation file format CLI override
        config.setdefault("stacking", {})["augmentation_file_format"] = cli_args.augmentation_file_format  # Apply augmentation file format override to config

    if hasattr(cli_args, "feature_sets") and cli_args.feature_sets is not None:  # Feature set strategies CLI override
        allowed = {"full", "pca", "rfe", "ga", "extra_trees"}  # Valid strategy identifier names
        strategies = {s.strip().lower() for s in cli_args.feature_sets.split(",") if s.strip()}  # Parse and normalize comma-separated strategy names
        invalid = strategies - allowed  # Identify any unrecognized strategy names
        if invalid:  # If any invalid strategy names were provided
            raise ValueError(f"Invalid --feature-sets values: {invalid}. Valid options are: {allowed}")  # Raise with explicit invalid name details
        fsc = config.setdefault("stacking", {}).setdefault("feature_sets_config", {})  # Access or create feature_sets_config section
        fsc["use_full"] = "full" in strategies  # Set full features toggle from parsed strategies
        fsc["use_pca"] = "pca" in strategies  # Set PCA toggle from parsed strategies
        fsc["use_rfe"] = "rfe" in strategies  # Set RFE toggle from parsed strategies
        fsc["use_ga"] = "ga" in strategies  # Set GA toggle from parsed strategies
        fsc["use_extra_trees"] = "extra_trees" in strategies  # Set Extra Trees toggle from parsed strategies

    if hasattr(cli_args, "explicit_features") and cli_args.explicit_features is not None:  # Explicit features CLI override
        explicit_list = [f.strip() for f in cli_args.explicit_features.split(",") if f.strip()]  # Parse and strip comma-separated feature names
        if not explicit_list:  # If the parsed list is empty after stripping whitespace
            raise ValueError("--features must provide at least one non-empty feature name")  # Raise with clear error message
        config.setdefault("stacking", {}).setdefault("feature_sets_config", {})["explicit_features"] = explicit_list  # Store parsed explicit feature list in config

    if hasattr(cli_args, "enable_memory_watcher") and cli_args.enable_memory_watcher is not None:  # Memory watcher CLI toggle
        config.setdefault("memory_watcher", {})["enabled"] = cli_args.enable_memory_watcher  # Apply watcher enabled override

    if hasattr(cli_args, "memory_watch_interval_seconds") and cli_args.memory_watch_interval_seconds is not None:  # Memory watcher interval CLI override
        config.setdefault("memory_watcher", {})["sample_interval_seconds"] = cli_args.memory_watch_interval_seconds  # Apply watcher interval override

    if hasattr(cli_args, "memory_watch_threshold_percent") and cli_args.memory_watch_threshold_percent is not None:  # Memory watcher threshold CLI override
        config.setdefault("memory_watcher", {})["system_memory_threshold_percent"] = cli_args.memory_watch_threshold_percent  # Apply watcher system threshold override

    if hasattr(cli_args, "enable_memory_tracemalloc") and cli_args.enable_memory_tracemalloc:  # Optional tracemalloc CLI toggle
        config.setdefault("memory_watcher", {})["capture_tracemalloc"] = True  # Enable optional Python allocation reports


def validate_training_progress_interval_minutes(value, source, *, math):
    """
    Validate a minutes-based training-progress interval.

    :param value: Configured interval in minutes.
    :param source: User-facing setting name used in validation errors.
    :return: Validated finite positive interval in minutes.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):  # Require a genuine YAML or CLI numeric value.
        raise ValueError(f"{source} must be a positive finite number of minutes")  # Reject empty, textual, and boolean values clearly.
    resolved = float(value)  # Normalize accepted numeric scalar types once.
    if not math.isfinite(resolved) or resolved <= 0:  # Reject zero, negatives, NaN, and infinities.
        raise ValueError(f"{source} must be a positive finite number of minutes")  # Identify the invalid option or configuration key.
    return resolved  # Return the validated minutes value without converting units here.


def validate_experiment_runs(value, source):
    """
    Validate repeated stacking experiment run count.

    :param value: Configured repeated-run count.
    :param source: User-facing setting name used in validation errors.
    :return: Validated run count.
    """

    if isinstance(value, bool) or not isinstance(value, int):  # Require a real integer value.
        raise ValueError(f"{source} must be an integer greater than or equal to 1")  # Reject booleans, floats, and strings.
    if value < 1:  # Reject zero and negative run counts.
        raise ValueError(f"{source} must be an integer greater than or equal to 1")  # Match existing configuration error style.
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
        entries = [entry.strip() for entry in value.split(",") if entry.strip()]  # Normalize non-empty key-value entries
        if not entries:  # Reject an empty CLI specification
            raise ValueError(f"{source} must contain full, ga, pca, rfe, or extra_trees assignments")  # Raise a descriptive empty-value error
        parsed_value = {}  # Accumulate parsed CLI assignments
        for entry in entries:  # Parse every requested feature-set count
            if entry.count("=") != 1:  # Require one unambiguous key-value separator
                raise ValueError(f"Invalid {source} entry: {entry}")  # Reject malformed CLI syntax
            key, raw_count = (part.strip().lower() for part in entry.split("=", 1))  # Normalize one feature-set assignment
            if key in parsed_value:  # Reject duplicate feature-set assignments
                raise ValueError(f"Duplicate {source} entry for {key}")  # Prevent last-writer ambiguity
            try:  # Convert the textual count without accepting floats
                parsed_value[key] = int(raw_count)  # Store the parsed integer count
            except (TypeError, ValueError):  # Reject non-integer process counts
                raise ValueError(f"{source}.{key} must be 0 or 1")  # Raise the supported-count contract
    elif isinstance(value, dict):  # Accept YAML and programmatic mappings
        parsed_value = dict(value)  # Copy caller-owned configuration before normalization
    else:  # Reject unsupported configuration representations
        raise ValueError(f"{source} must be a mapping or comma-separated assignments")  # Raise the accepted representation contract
    unknown_keys = {str(key).strip().lower() for key in parsed_value} - set(FEATURE_SET_WORKER_KEYS)  # Identify unsupported feature-set identities
    if unknown_keys:  # Reject unknown identities instead of silently ignoring them
        raise ValueError(f"Invalid {source} feature sets: {sorted(unknown_keys)}")  # Report every unsupported identity
    normalized = {key: 0 for key in FEATURE_SET_WORKER_KEYS}  # Start with explicit sequential fallbacks
    for raw_key, raw_count in parsed_value.items():  # Validate every configured process count
        key = str(raw_key).strip().lower()  # Normalize the mapping key
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):  # Require genuine integer counts
            raise ValueError(f"{source}.{key} must be 0 or 1")  # Reject booleans, floats, and strings from YAML mappings
        if raw_count > 1:  # Reject unsupported multiple workers per feature set explicitly
            raise ValueError(f"{source}.{key} values greater than 1 are not safely supported")  # Prevent false multi-worker claims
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
    stacking_config.setdefault("methods", {}).update({"augmentation": False, "automl": False, "feature_selection": False, "hyperparameter_optimization": False, "stacking": True})  # Disable every optional pipeline stage and force stacking evaluation.
    stacking_config.setdefault("feature_sets_config", {}).update({"use_full": True, "use_pca": False, "use_rfe": False, "use_ga": False, "use_extra_trees": False, "explicit_features": []})  # Restrict evaluation to the unmodified full feature set.
    config.setdefault("execution", {})["test_data_augmentation"] = False  # Prevent augmented test evaluation in isolated stacking mode.
    config.setdefault("explainability", {})["enabled"] = False  # Prevent explainability work after the requested classifier evaluation.
    config.setdefault("memory_watcher", {})["enabled"] = False  # Prevent an additional watcher process in isolated stacking mode.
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
        raise ValueError("stacking.stacking_only and stacking.automl_only cannot both be true")  # Require one isolated execution path.
    stacking_config.setdefault("methods", {}).update({"augmentation": False, "automl": True, "feature_selection": False, "hyperparameter_optimization": False, "stacking": False})  # Disable the regular grid and retain only AutoML.
    config.setdefault("execution", {})["test_data_augmentation"] = False  # Prevent augmented test evaluation in isolated AutoML mode.
    config.setdefault("explainability", {})["enabled"] = False  # Prevent regular classifier explainability work.
    config.setdefault("memory_watcher", {})["enabled"] = False  # Prevent an additional watcher process in isolated AutoML mode.
    return config  # Return the normalized isolated AutoML configuration.
