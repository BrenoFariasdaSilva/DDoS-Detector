"""Stacking notification composition; callers continue to own Telegram transport.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

from utils.oom_artifact import record_validated_recovery


def build_telegram_combination_header(
    name,
    model_name,
    augmentation_ratio,
    hyperparameters_enabled,
    include_model,
    experiment_run,
    *,
    parse_persisted_experiment_run_value,
):
    """
    Build a Telegram combination header reflecting the current evaluation configuration.

    :param name: Feature set name for the current evaluation.
    :param model_name: Model name being evaluated.
    :param augmentation_ratio: Augmentation ratio float or None when augmentation is not active.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active for this run.
    :param include_model: Whether to append the classifier name to the header.
    :param experiment_run: Optional one-based repeated experiment run index.
    :return: Human-readable combination header string.
    """

    feature_label = "PCA" if name == "PCA Components" else name  # Normalize PCA wording for compact progress labels
    # Build explicit HP mode label
    hyperparameter_label = "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
    # Build the active training-mode label.
    augmentation_label = (
        f"Training Augmentation Ratio = {augmentation_ratio:.2f}"
        if augmentation_ratio is not None
        else "Original Training Data"
    )
    parts = [feature_label, hyperparameter_label, augmentation_label]  # Build configuration label in the expected order
    if experiment_run is not None:  # Add run context only when the caller provides it.
        # Prefix the visible run index.
        parts.insert(0, f"Run {parse_persisted_experiment_run_value(experiment_run, 'experiment_run')}")
    if include_model:  # Add classifier name only where the caller expects legacy trailing model identity.
        parts.append(model_name)  # Append classifier name to preserve existing default header format.

    return " - ".join(parts)


def build_cached_telegram_result_messages(
    cached_result,
    feature_set_name,
    model_name,
    augmentation_ratio,
    hyperparameters_enabled,
    execution_mode_str,
    *,
    BackgroundColors,
    Style,
    build_telegram_combination_header,
    calculate_execution_time,
    format_result_value,
    resolve_result_metric_float,
):
    """
    Build the established cached-result console summary and Telegram message.

    :param cached_result: Persisted result row recovered without recomputation.
    :param feature_set_name: Active feature-set display name.
    :param model_name: Active classifier display name.
    :param augmentation_ratio: Active augmentation ratio or None.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :param execution_mode_str: Runtime execution mode fallback.
    :return: Tuple containing console summary and Telegram message.
    """

    # Reuse the established evaluation label with row run metadata.
    combination_header = build_telegram_combination_header(
        feature_set_name,
        model_name,
        augmentation_ratio,
        hyperparameters_enabled,
        experiment_run=cached_result.get("experiment_run"),
    )
    # Resolve execution mode from the persisted row
    cached_execution_mode = cached_result.get("execution_mode", execution_mode_str)
    # Preserve the established CamelCase mode label
    evaluation_mode = (
        str(cached_execution_mode).replace("_", " ").title().replace(" ", "")
        if cached_execution_mode
        else "SeparateFiles"
    )
    acc = cached_result.get("accuracy", "N/A")  # Recover persisted accuracy
    # Recover canonical weighted precision with legacy read fallback.
    prec = resolve_result_metric_float(cached_result, "weighted_precision")
    # Recover canonical weighted recall with legacy read fallback.
    rec = resolve_result_metric_float(cached_result, "weighted_recall")
    # Recover authoritative weighted F1 with legacy read fallback.
    f1 = resolve_result_metric_float(cached_result, "weighted_f1_score")
    macro_f1 = resolve_result_metric_float(cached_result, "macro_f1_score")  # Recover macro F1 when available.
    fpr = cached_result.get("fpr", "N/A")  # Recover persisted false-positive rate
    fnr = cached_result.get("fnr", "N/A")  # Recover persisted false-negative rate
    cached_elapsed = cached_result.get("elapsed_time_s", 0)  # Recover persisted elapsed seconds
    # Normalize persisted elapsed seconds for display
    cached_elapsed = int(round(float(cached_elapsed))) if cached_elapsed is not None else 0
    # Format elapsed time through the established duration formatter
    cached_human_time = calculate_execution_time(cached_elapsed)
    # Report explicit averaging semantics for recovered results.
    cached_msg = (
        f"{BackgroundColors.CYAN}{model_name}{BackgroundColors.GREEN}: Mode"
        f" {BackgroundColors.CYAN}{evaluation_mode}{BackgroundColors.GREEN} | Weighted F1-Score"
        f" {BackgroundColors.CYAN}{format_result_value(f1)}{BackgroundColors.GREEN} | Macro F1-Score:"
        f" {BackgroundColors.CYAN}{format_result_value(macro_f1)}{BackgroundColors.GREEN} | Accuracy:"
        f" {BackgroundColors.CYAN}{acc}{BackgroundColors.GREEN} | Weighted Precision:"
        f" {BackgroundColors.CYAN}{format_result_value(prec)}{BackgroundColors.GREEN} | Weighted Recall:"
        f" {BackgroundColors.CYAN}{format_result_value(rec)}{BackgroundColors.GREEN} | FPR:"
        f" {BackgroundColors.CYAN}{fpr}{BackgroundColors.GREEN} | FNR:"
        f" {BackgroundColors.CYAN}{fnr}{BackgroundColors.GREEN} | Training Time:"
        f" {BackgroundColors.CYAN}{cached_elapsed}s{BackgroundColors.GREEN} | Execution Time:"
        f" {BackgroundColors.CYAN}{cached_elapsed}s{BackgroundColors.GREEN} | Total Time:"
        f" {BackgroundColors.CYAN}{cached_human_time}{BackgroundColors.GREEN}"
        f" ({BackgroundColors.CYAN}{cached_elapsed}s{BackgroundColors.GREEN}){Style.RESET_ALL}"
    )
    # Preserve the existing cache notification wording
    telegram_msg = (
        "[CACHE] Recovered saved result without fit, prediction, or metric recomputation |"
        f" {combination_header}\n{cached_msg}"
    )
    record_validated_recovery(f"{feature_set_name}/{model_name}", combination_header)
    from utils.stacking.canonical_cache import metadata

    proof = metadata(cached_result)
    status = (proof or {}).get("status")
    label = (
        "[CACHE] [VERIFIED]"
        if status == "verified"
        else "[CACHE] [LEGACY TRUSTED]" if status == "legacy_trusted" else "[CACHE]"
    )
    return f"{label} {cached_msg}", telegram_msg.replace("[CACHE]", label, 1)


def build_telegram_pipeline_summary(
    config,
    dataset_path,
    dataset_name,
    classification_mode,
    attack_types_list,
    include_attack_types,
    *,
    CONFIG,
    FEATURE_PROCESS_START_METHOD,
    classifier_catalog,
    ensure_execution_id,
    resolve_cached_rerun_count,
    validate_experiment_runs,
    validate_feature_set_workers,
):
    """
    Build a Telegram message bundle describing the pipeline that will run.

    :param config: Configuration dictionary.
    :param dataset_path: Optional dataset path being processed.
    :param dataset_name: Optional dataset name being processed.
    :param classification_mode: Optional classification mode string.
    :param attack_types_list: Optional list of attack types for combined-files evaluation.
    :param include_attack_types: Whether to include attack type details when provided.
    :return: List of Telegram message lines.
    """

    if config is None:
        config = CONFIG

    execution_cfg = config.get("execution", {})
    stacking_cfg = config.get("stacking", {})
    methods_cfg = stacking_cfg.get("methods", {})
    feature_sets_cfg = stacking_cfg.get("feature_sets_config", {})

    # Mirror the classifier identities and order exposed by the model factory
    available_classifiers = list(classifier_catalog.STACKING_NAMES) + [
        name
        for name in classifier_catalog.OPTIONAL_STACKING_NAMES
        if name in (config.get("stacking", {}).get("enabled_classifiers") or [])
    ]
    # Read the optional classifier filter with model-factory fallback semantics
    configured_classifiers = stacking_cfg.get("enabled_classifiers", None)
    # Match model-factory defaults while requiring explicit neural selection
    enabled_classifiers = (
        [
            name
            for name in available_classifiers
            if name not in ("FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM")
        ]
        if configured_classifiers is None
        else [name for name in available_classifiers if name in list(dict.fromkeys(configured_classifiers))]
    )
    # Resolve classifiers excluded from this execution
    disabled_classifiers = [name for name in available_classifiers if name not in enabled_classifiers]
    feature_methods = []
    if feature_sets_cfg.get("use_full", True):
        feature_methods.append("Full")
    if feature_sets_cfg.get("use_pca", True):
        feature_methods.append("PCA")
    if feature_sets_cfg.get("use_rfe", True):
        feature_methods.append("RFE")
    if feature_sets_cfg.get("use_ga", True):
        feature_methods.append("GA")
    if feature_sets_cfg.get("use_extra_trees", True):  # Include Extra Trees in startup feature-method summary
        feature_methods.append("Extra Trees")  # Report Extra Trees as an enabled feature-selection method

    explicit_features = feature_sets_cfg.get("explicit_features", []) or []
    if explicit_features:
        feature_methods.append(f"Explicit({len(explicit_features)})")

    feature_selection_enabled = methods_cfg.get("feature_selection", True)
    hyperparameters_enabled = methods_cfg.get("hyperparameter_optimization", True)
    augmentation_enabled = methods_cfg.get("augmentation", True)
    automl_enabled = methods_cfg.get("automl", True)
    stacking_enabled = methods_cfg.get("stacking", True)
    test_data_augmentation = execution_cfg.get("test_data_augmentation", True)
    augmentation_ratios = stacking_cfg.get("augmentation_ratios", [0.25, 0.50, 0.75, 1.00])
    # Resolve repeated runs for the consolidated startup notification
    experiment_runs = validate_experiment_runs(stacking_cfg.get("experiment_runs", 1))
    # Resolve persistent process configuration for startup notification
    feature_set_workers = validate_feature_set_workers(config.get("evaluation", {}).get("feature_set_workers", None))
    # Read compiled skip rules for startup notification.
    skip_rules = tuple(stacking_cfg.get("compiled_skip_combinations", ()))
    # Read resolved skip-rule source for startup notification.
    skip_source = stacking_cfg.get("skip_combinations_source", "Default")
    # Read compiled allowlist rules for startup notification.
    only_rules = tuple(stacking_cfg.get("compiled_only_combinations", ()))
    # Read resolved allowlist source for startup notification.
    only_source = stacking_cfg.get("only_combinations_source", "Default")
    # Read OOM restart toggle for startup notification.
    auto_restart_on_oom = bool(stacking_cfg.get("auto_restart_on_oom", True))
    model_recovery_enabled = bool(stacking_cfg.get("model_recovery", False))  # Read recovery notification state.
    # Read cache-driven rerun count for startup notification.
    rerun_cached_experiment_count = resolve_cached_rerun_count(config)
    # Resolve the stable top-level execution identity for startup visibility.
    execution_id = ensure_execution_id(config)

    # Resolve the effective dataset source for the consolidated notification
    dataset_display = dataset_path if dataset_path else "config.yaml (default)"
    # Resolve one authoritative execution mode label
    resolved_mode = classification_mode or execution_cfg.get("execution_mode", "both")
    lines = [  # Assemble the complete startup configuration in display order
        f"Dataset: {dataset_display}",  # Report every resolved dataset path
        # Report every resolved dataset identity when available
        f"Dataset name: {dataset_name}" if dataset_name else None,
        f"Execution ID: {execution_id}",  # Report copyable top-level execution identity.
        f"Execution mode: {resolved_mode}",  # Report the authoritative classification mode once
        f"Experiment runs: {experiment_runs}",  # Report repeated-run count in the first Telegram summary
        # Report requested complete cached reruns.
        f"Rerun cached experiments: {rerun_cached_experiment_count if rerun_cached_experiment_count else 'OFF'}",
        # Report all pipeline method toggles
        (
            f"Methods: Feature Selection: {'ON' if feature_selection_enabled else 'OFF'}, Hyperparameters:"
            f" {'ON' if hyperparameters_enabled else 'OFF'}, Data Augmentation:"
            f" {'ON' if augmentation_enabled else 'OFF'}, AutoML: {'ON' if automl_enabled else 'OFF'}, Stacking:"
            f" {'ON' if stacking_enabled else 'OFF'}"
        ),
        # Report classifiers instantiated by the model factory
        f"Enabled classifiers: {', '.join(enabled_classifiers) if enabled_classifiers else 'None'}",
        # Report classifiers excluded from the model factory
        f"Disabled classifiers: {', '.join(disabled_classifiers) if disabled_classifiers else 'None'}",
        # Report the configured feature-set strategies
        f"Feature selection methods: {', '.join(feature_methods) if feature_methods else 'None'}",
        # Report process isolation configuration
        (
            f"Feature-set workers: full={feature_set_workers['full']}, ga={feature_set_workers['ga']},"
            f" pca={feature_set_workers['pca']}, rfe={feature_set_workers['rfe']},"
            f" extra_trees={feature_set_workers['extra_trees']} | start method: {FEATURE_PROCESS_START_METHOD}"
        ),
        f"Auto-restart on OOM: {'ON' if auto_restart_on_oom else 'OFF'}",  # Report OOM restart setting.
        f"Historical model recovery: {'ON' if model_recovery_enabled else 'OFF'}",  # Report recovery state.
        # Report skip-rule source and normalized rules.
        f"Skip combinations: {len(skip_rules)} rule(s) from {skip_source}"
        + (f" | {', '.join(rule.canonical for rule in skip_rules)}" if skip_rules else ""),
        # Report allowlist source and normalized rules.
        f"Only combinations: {len(only_rules)} rule(s) from {only_source}"
        + (f" | {', '.join(rule.canonical for rule in only_rules)}" if only_rules else ""),
        # Report the independent augmented-test toggle
        f"Test data augmentation: {'ON' if test_data_augmentation else 'OFF'}",
    ]

    if augmentation_enabled and test_data_augmentation:
        # Report configured ratios without Python list formatting
        lines.append(f"Data augmentation ratios: {', '.join(f'{int(r * 100)}%' for r in augmentation_ratios)}")

    if include_attack_types and attack_types_list:
        lines.append(
            f"Attack types: {len(attack_types_list)} attack types: {', '.join(str(a) for a in attack_types_list)}"
        )

    return [line for line in lines if line]
