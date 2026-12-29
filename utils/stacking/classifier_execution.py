"""Classifier execution implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from contextlib import ExitStack
from functools import partial
from utils.stacking import run_eta
from utils.stacking.run_context import at_fit_entry, encode, scope
from utils.stacking.cache_identity import ResumeCache, bind_task_models, select_result
from utils.stacking.classifier_result_reporting import EvaluationState, report_evaluation
from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from typing import Any
from utils.lstm_sequences import indexed_sequences


def _request_fit(key, train, test):
    """Recheck after locked recovery, before cloning, forest conversion or sequence construction."""
    from utils.stacking.run_artifacts import in_run_lane

    if in_run_lane():
        from utils.stacking.run_scheduler import request_phase

        dtype = getattr(train, "dtype", None)
        if dtype is None:
            import numpy as np

            dtype = np.result_type(*train.dtypes)
        request_phase(key, train_rows=len(train), test_rows=len(test), dtype=str(dtype))


def reserve_evaluation(task, reference, config, attacks, runtime):
    """Share the worker reservation and reload after any competing writer has finished."""
    payload = {"cache_ref_file": reference, "config": config, "attack_types_combined": attacks}
    lock = runtime.acquire_feature_process_combination_lock(task, payload)
    try:
        return lock, runtime.load_cache_results(reference, config=config, notify_discovery=False)
    except BaseException:
        lock.close()
        raise


def fit_classifier_with_progress(
    model,
    X_train,
    y_train,
    feature_set,
    classifier_name,
    config=None,
    fit_kwargs=None,
    hyperparameters_enabled=None,
    augmentation_ratio=None,
    eta_callback=None,
    estimated_total_seconds=None,
    cancellation_checker=None,
    local_combination_index=None,
    local_combination_total=None,
    active_workers_callback=None,
    previous_run_duration_label='unavailable',
    eta_pending_run_experiments_label='unavailable',
    forest_dataset_file=None,
    *,
    _runtime,
):
    """
    Fit one estimator with public training-unit callbacks or heartbeat reporting.

    :param model: Estimator instance to fit.
    :param X_train: Training feature matrix passed through unchanged.
    :param y_train: Training labels passed through unchanged.
    :param feature_set: Feature-set name or artifact label.
    :param classifier_name: Classifier identity shown in progress output.
    :param config: Configuration dictionary using global CONFIG when None.
    :param fit_kwargs: Optional public fit keyword arguments to preserve and extend.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active, or None outside an evaluation
        combination.
    :param augmentation_ratio: Authoritative augmentation ratio, or None for original data.
    :param eta_callback: Optional callback receiving the first emitted nonfinal ETA label.
    :param estimated_total_seconds: Optional historical total duration for heartbeat-only ETA.
    :param previous_run_duration_label: Persisted earlier run duration label.
    :param eta_pending_run_experiments_label: Historical duration sum for pending run experiments.
    :param cancellation_checker: Optional callable returning True when this active fit should abort at a safe boundary.
    :return: The fitted estimator returned by its original fit method.
    """

    if classifier_name == "StackingClassifier" and hyperparameters_enabled:
        from utils.stacking.hpo_destination import check_tuned_ensemble

        check_tuned_ensemble(hyperparameters_enabled, _runtime.CONFIG if config is None else config)
    options = dict(fit_kwargs or {})  # Copy only the small fit-options mapping without copying training data.
    model_type = type(model)  # Require the exact installed estimator class before enabling genuine progress.

    def raise_if_cancelled() -> None:
        if callable(cancellation_checker) and cancellation_checker():
            raise _runtime.RuntimeSkipRequested(f"Runtime skip requested for active {classifier_name}")

    if model_type is _runtime.XGBClassifier:  # Use XGBoost's public boosting callback for exact rounds.
        total_rounds = int(model.get_num_boosting_rounds())  # Read the public configured boosting-round total.
        progress = _runtime.build_training_progress(
            feature_set,
            classifier_name,
            total_rounds,
            "Round",
            heartbeat=False,
            config=config,
            hyperparameters_enabled=hyperparameters_enabled,
            augmentation_ratio=augmentation_ratio,
            eta_callback=eta_callback,
            local_combination_index=local_combination_index,
            local_combination_total=local_combination_total,
            active_workers_callback=active_workers_callback,
            previous_run_duration_label=previous_run_duration_label,
            eta_pending_run_experiments_label=eta_pending_run_experiments_label,
        )  # Create contextual genuine XGBoost round reporter.
        existing_callbacks = model.get_params(deep=False).get(
            "callbacks"
        )  # Preserve the estimator's existing public callbacks exactly.

        callback_base: type = _runtime.XGBoostProgressCallback

        class CancellableXGBoostProgressCallback(callback_base):
            def after_iteration(self, model, epoch, evals_log):
                raise_if_cancelled()
                return super().after_iteration(model, epoch, evals_log)

        callback_list = [CancellableXGBoostProgressCallback(progress)] + list(
            existing_callbacks or []
        )  # Prepend the non-stopping progress callback while preserving existing callback order.
        model.set_params(callbacks=callback_list)  # Install callbacks through XGBoost's public estimator parameter API.
        try:  # Restore the original callback parameter after every fit outcome.
            with progress:  # Scope callback timing to the original blocking fit.
                return model.fit(X_train, y_train, **options)  # Execute one unchanged XGBoost fit call.
        finally:  # Restore callback identity even when XGBoost training raises.
            model.set_params(
                callbacks=existing_callbacks
            )  # Remove only the temporary progress callback from model identity and serialization.

    if model_type is _runtime.lgb.LGBMClassifier:  # Use LightGBM's public iteration callback for exact iterations.
        total_iterations = int(
            model.get_params(deep=False).get("n_estimators", 100)
        )  # Read the public configured boosting-iteration total.
        progress = _runtime.build_training_progress(
            feature_set,
            classifier_name,
            total_iterations,
            "Iteration",
            heartbeat=False,
            config=config,
            hyperparameters_enabled=hyperparameters_enabled,
            augmentation_ratio=augmentation_ratio,
            eta_callback=eta_callback,
            local_combination_index=local_combination_index,
            local_combination_total=local_combination_total,
            active_workers_callback=active_workers_callback,
            previous_run_duration_label=previous_run_duration_label,
            eta_pending_run_experiments_label=eta_pending_run_experiments_label,
        )  # Create contextual genuine LightGBM iteration reporter.
        existing_callbacks = list(
            options.get("callbacks") or []
        )  # Preserve any caller-supplied public LightGBM callbacks.

        def report_lightgbm_iteration(environment) -> None:  # Adapt the public LightGBM callback environment
            """
            Report one completed LightGBM boosting iteration.

            :param environment: Public LightGBM callback environment.
            :return: None.
            """

            raise_if_cancelled()
            progress.report_unit(
                environment.iteration - environment.begin_iteration + 1
            )  # Convert the public iteration index into completed iterations.

        setattr(
            report_lightgbm_iteration, "order", 0
        )  # Run non-mutating progress before callbacks that may stop training.
        setattr(
            report_lightgbm_iteration, "before_iteration", False
        )  # Report only after a boosting iteration completes.
        options["callbacks"] = [
            report_lightgbm_iteration
        ] + existing_callbacks  # Preserve existing callbacks after the temporary progress callback.
        with progress:  # Scope callback timing to the original blocking fit.
            return model.fit(X_train, y_train, **options)  # Execute one unchanged LightGBM fit call.

    if (
        model_type is _runtime.GradientBoostingClassifier
    ):  # Use sklearn's public monitor callback for exact completed stages.
        total_stages = int(
            model.get_params(deep=False).get("n_estimators", 100)
        )  # Read the public configured boosting-stage total.
        progress = _runtime.build_training_progress(
            feature_set,
            classifier_name,
            total_stages,
            "Stage",
            heartbeat=True,
            config=config,
            hyperparameters_enabled=hyperparameters_enabled,
            augmentation_ratio=augmentation_ratio,
            eta_callback=eta_callback,
            estimated_total_seconds=estimated_total_seconds,
            local_combination_index=local_combination_index,
            local_combination_total=local_combination_total,
            active_workers_callback=active_workers_callback,
            previous_run_duration_label=previous_run_duration_label,
            eta_pending_run_experiments_label=eta_pending_run_experiments_label,
        )  # Create contextual genuine Gradient Boosting stage reporter.
        existing_monitor = options.get("monitor")  # Preserve any caller-supplied public monitor callback.

        def report_gradient_stage(
            stage_index, estimator, local_variables
        ) -> bool:  # Adapt sklearn's public stage monitor
            """
            Report one completed Gradient Boosting stage and preserve an existing monitor result.

            :param stage_index: Zero-based completed boosting-stage index.
            :param estimator: Active GradientBoostingClassifier instance.
            :param local_variables: Public monitor local-variable mapping.
            :return: Existing monitor stop decision or False.
            """

            stop_training = (
                bool(existing_monitor(stage_index, estimator, local_variables)) if callable(existing_monitor) else False
            )  # Preserve an existing monitor's stop decision.
            raise_if_cancelled()
            progress.report_unit(stage_index + 1)  # Convert the zero-based monitor index into completed stages.
            return stop_training  # Preserve existing early-stop behavior without adding any stop condition.

        options["monitor"] = report_gradient_stage  # Install the composed callback through sklearn's public fit API.
        active_config = config if config is not None else _runtime.CONFIG
        profile_cfg = active_config.get("stacking", {}).get("gradient_boosting_performance", {})
        profile_directory = _runtime.os.environ.get("DDOS_GB_PROFILE_DIR") or profile_cfg.get("profile_directory")
        profile_context = {
            "feature_set": feature_set,
            "classifier": classifier_name,
            "experiment_run": active_config.get("stacking", {}).get("experiment_run", 1),
            "execution_id": active_config.get("runtime", {}).get("execution_id"),
            "dataset": forest_dataset_file,
            "augmentation_ratio": augmentation_ratio,
            "hyperparameters_enabled": hyperparameters_enabled,
            "combination_index": local_combination_index,
        }
        training_audit: list[Any] | None = [] if profile_cfg.get("training_workers", "auto") not in (0, 1) else None
        with progress:  # Scope callback timing to the original blocking fit.

            def fit_with_profile(estimator, X, y, fit_options):
                return _runtime.fit_gradient_profiled(
                    estimator,
                    X,
                    y,
                    fit_options,
                    profile_directory,
                    profile_cfg.get("detailed_profile", False) is True
                    or _runtime.os.environ.get("DDOS_GB_DETAILED_PROFILE") == "1",
                    profile_context,
                )

            fitted = _runtime.fit_gradient_training(
                model, X_train, y_train, options, fit_with_profile, active_config, audit=training_audit
            )
        try:
            if training_audit is not None:
                counts: dict[Any, Any] = {}
                for event in training_audit:
                    key = (event["workers"], event["reason"])
                    counts[key] = counts.get(key, 0) + 1
                print(f"{progress.combination_prefix}[GRADIENT BOOSTING TRAINING WORKERS] {counts}", flush=True)
            print(
                f"{progress.combination_prefix}[GRADIENT BOOSTING FIT] Feature Set:"
                f" {progress.feature_set}{progress.combination_fields} | Completed Stages:"
                f" {fitted.n_estimators_}/{total_stages} | PID: {_runtime.os.getpid()}",
                flush=True,
            )
        except Exception:
            pass
        return fitted

    if (
        model_type is _runtime.RandomForestClassifier
        and int(model.n_jobs or 1) == 1
        and not model.warm_start
        and not model.oob_score
    ):  # Grow one sequential tree per exact warm-start increment.
        original_estimators = int(model.n_estimators)  # Preserve the configured forest size.
        progress = _runtime.build_training_progress(
            feature_set,
            classifier_name,
            original_estimators,
            "Tree",
            heartbeat=False,
            config=config,
            hyperparameters_enabled=hyperparameters_enabled,
            augmentation_ratio=augmentation_ratio,
            eta_callback=eta_callback,
            estimated_total_seconds=estimated_total_seconds,
            local_combination_index=local_combination_index,
            local_combination_total=local_combination_total,
            active_workers_callback=active_workers_callback,
            previous_run_duration_label=previous_run_duration_label,
            eta_pending_run_experiments_label=eta_pending_run_experiments_label,
        )  # Create factual per-tree progress reporting.
        return _runtime.random_forest_classifier.fit_sequential(
            model,
            X_train,
            y_train,
            options,
            progress,
            config=config,
            feature_set=feature_set,
            classifier_name=classifier_name,
            augmentation_ratio=augmentation_ratio,
            forest_dataset_file=forest_dataset_file,
            raise_if_cancelled=raise_if_cancelled,
            get_array_nbytes=_runtime.get_array_nbytes,
            create_feature_process_temp_directory=_runtime.create_feature_process_temp_directory,
            cleanup_feature_process_directory=_runtime.cleanup_feature_process_directory,
            format_training_feature_set=_runtime.format_training_feature_set,
            write_memory_phase_event=_runtime.write_memory_phase_event,
        )

    if model_type in (
        _runtime.AutoencoderClassifier,
        _runtime.FTTransformerClassifier,
        _runtime.LSTMClassifier,
        _runtime.ResNet18Classifier,
        _runtime.TabularResNetClassifier,
    ):  # Use neural estimators' internal epoch callback for exact epoch progress.
        total_epochs = int(model.get_params(deep=False).get("epochs", 1))  # Read the configured neural epoch total.
        progress = _runtime.build_training_progress(
            feature_set,
            classifier_name,
            total_epochs,
            "Epoch",
            heartbeat=True,
            config=config,
            hyperparameters_enabled=hyperparameters_enabled,
            augmentation_ratio=augmentation_ratio,
            eta_callback=eta_callback,
            estimated_total_seconds=estimated_total_seconds,
            local_combination_index=local_combination_index,
            local_combination_total=local_combination_total,
            active_workers_callback=active_workers_callback,
            previous_run_duration_label=previous_run_duration_label,
            eta_pending_run_experiments_label=eta_pending_run_experiments_label,
        )  # Create contextual genuine neural epoch reporter with heartbeat ETA.
        existing_progress_callback = getattr(
            model, "progress_callback", None
        )  # Preserve any caller-installed callback.

        def report_neural_epoch(epoch: int) -> None:
            raise_if_cancelled()
            progress.report_unit(epoch)

        model.progress_callback = report_neural_epoch  # Attach only the temporary reporting callback.
        try:  # Restore callback state after every fit outcome.
            with progress:  # Scope callback timing to the original blocking fit.
                return model.fit(X_train, y_train, **options)  # Execute one unchanged neural fit call.
        finally:  # Remove the temporary progress callback before persistence.
            if existing_progress_callback is None:  # Restore absence when no callback existed.
                delattr(model, "progress_callback")  # Remove transient callback attribute.
            else:  # Restore caller-provided callback when present.
                model.progress_callback = existing_progress_callback  # Restore original callback object.

    progress = _runtime.build_training_progress(
        feature_set,
        classifier_name,
        heartbeat=True,
        config=config,
        hyperparameters_enabled=hyperparameters_enabled,
        augmentation_ratio=augmentation_ratio,
        eta_callback=eta_callback,
        estimated_total_seconds=estimated_total_seconds,
        local_combination_index=local_combination_index,
        local_combination_total=local_combination_total,
        active_workers_callback=active_workers_callback,
        previous_run_duration_label=previous_run_duration_label,
        eta_pending_run_experiments_label=eta_pending_run_experiments_label,
    )  # Use contextual heartbeat reporting for estimators without safe public training units.
    with progress:  # Ensure the heartbeat stops after success, failure, or interruption.
        if classifier_name == "StackingClassifier":
            from utils.stacking.selection_validation import check_ensemble_projection

            check_ensemble_projection(feature_set, config or {})
        if classifier_name == "StackingClassifier" and feature_set == "PCA Components":
            from utils.stacking.fold_preprocessing import fit_projected_ensemble

            return fit_projected_ensemble(model, X_train, y_train, options)
        return model.fit(X_train, y_train, **options)  # Preserve the estimator's original single blocking fit call.


def evaluate_stacking_classifier(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    config=None,
    training_ram_stats=None,
    fit_model=True,
    notification_context=None,
    feature_set=None,
    hyperparameters_enabled=None,
    augmentation_ratio=None,
    training_eta_callback=None,
    local_combination_index=None,
    local_combination_total=None,
    previous_run_duration_label='unavailable',
    eta_pending_run_experiments_label='unavailable',
    class_labels=None,
    estimated_training_seconds=None,
    *,
    _runtime,
):
    """
    Trains the StackingClassifier model and evaluates its performance on the test set.

    :param model: The fitted StackingClassifier model object.
    :param X_train: Training features (pandas DataFrame or numpy array with feature names).
    :param y_train: Training target labels (encoded Series/array).
    :param X_test: Testing features (pandas DataFrame or numpy array with feature names).
    :param y_test: Testing target labels (encoded Series/array).
    :param config: Configuration dictionary (uses global CONFIG if None).
    :param training_ram_stats: Mutable holder receiving classifier training RAM statistics.
    :param fit_model: Whether to fit on original training data before prediction.
    :param notification_context: Exact evaluation combination label for remote notifications.
    :param feature_set: Feature-set name used for training progress output.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active, or None outside an evaluation
        combination.
    :param augmentation_ratio: Authoritative augmentation ratio, or None for original data.
    :param training_eta_callback: Optional callback receiving the first emitted nonfinal training ETA.
    :param previous_run_duration_label: Persisted earlier run duration label.
    :param eta_pending_run_experiments_label: Historical duration sum for pending run experiments.
    :param estimated_training_seconds: Optional historical fit-to-metrics estimate.
    :param class_labels: Original labels in fitted LabelEncoder order, or None when unavailable.
    :return: Metrics tuple preserving (accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, elapsed
        time, predictions) before appended macro and per-class F1 values.
    """

    try:
        if config is None:  # Use global configuration when no explicit configuration is supplied.
            config = _runtime.CONFIG  # Assign global CONFIG fallback.
        training_ram_monitor = None  # Initialize stacking RAM monitor state for exception-safe cleanup.
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Starting"
            f" {'training and evaluation' if fit_model else 'persisted-model evaluation'} of Stacking"
            f" Classifier...{_runtime.Style.RESET_ALL}"
        )  # Output the verbose message

        start_time = _runtime.time.time()  # Record the start time for timing training and prediction
        training_time_seconds = 0.0  # Track fit-only runtime for phase-separated results.
        inference_time_seconds = 0.0  # Track prediction-only runtime for phase-separated results.

        if fit_model:  # Fit only during the original-data training lifecycle.
            _runtime.log_training_phase(
                feature_set, "StackingClassifier", "Training", "Started", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual stacking training separately from later phases.
            _runtime.sys.stdout.flush()  # Flush stdout before stacking training to ensure logs are visible under nohup
            training_ram_monitor = _runtime.start_training_ram_monitor(
                _runtime.TRAINING_RAM_SAMPLE_INTERVAL_SECONDS
            )  # Start RAM monitoring immediately before stacking fit.
            training_started_at = _runtime.time.perf_counter()  # Start fit-only phase timer.
            try:  # Ensure RAM monitoring stops even when stacking fit fails.
                _runtime.fit_classifier_with_progress(
                    model,
                    X_train,
                    y_train,
                    feature_set,
                    "StackingClassifier",
                    config=config,
                    hyperparameters_enabled=hyperparameters_enabled,
                    augmentation_ratio=augmentation_ratio,
                    eta_callback=training_eta_callback,
                    estimated_total_seconds=estimated_training_seconds,
                    local_combination_index=local_combination_index,
                    local_combination_total=local_combination_total,
                    previous_run_duration_label=previous_run_duration_label,
                    eta_pending_run_experiments_label=eta_pending_run_experiments_label,
                )  # Preserve contextual single public stacking fit reporting.
            finally:  # Stop RAM monitoring immediately after stacking fit exits.
                training_time_seconds = _runtime.time.perf_counter() - training_started_at  # Stop fit-only phase timer.
                stacking_ram_summary = _runtime.stop_training_ram_monitor(
                    training_ram_monitor
                )  # Summarize RAM usage across this stacking fit.
                _runtime.store_training_ram_stats(
                    training_ram_stats, stacking_ram_summary
                )  # Associate RAM statistics with this stacking classifier only.
                training_ram_monitor = None  # Clear monitor state after stop processing.
            if stacking_ram_summary.get("thread_alive", False):  # Verify whether sampler thread cleanup completed.
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] RAM monitor thread remained alive after training"
                    f" StackingClassifier.{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Log monitor cleanup anomaly without changing stacking results.
            _runtime.log_training_phase(
                feature_set, "StackingClassifier", "Training", "Completed", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual fit completion without implying combination completion.
        else:
            _runtime.store_training_ram_stats(
                training_ram_stats, _runtime.stop_training_ram_monitor(None)
            )  # Preserve RAM-stat shape without starting a training monitor.
            _runtime.log_training_phase(
                feature_set,
                "StackingClassifier",
                "Training",
                "Skipped (persisted model)",
                hyperparameters_enabled,
                augmentation_ratio,
            )  # Record contextual loaded stacking evaluation without fit.

        _runtime.log_training_phase(
            feature_set, "StackingClassifier", "Prediction", "Started", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual stacking prediction as distinct from training.
        prediction_started_at = _runtime.time.perf_counter()  # Start prediction-only phase timer.
        y_pred = model.predict(X_test)  # Predict the labels for the test set
        inference_time_seconds = (
            _runtime.time.perf_counter() - prediction_started_at
        )  # Stop prediction-only phase timer.
        _runtime.log_training_phase(
            feature_set, "StackingClassifier", "Prediction", "Completed", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual prediction completion before metric computation.

        elapsed_time = _runtime.time.time() - start_time  # Calculate the total time elapsed
        if training_ram_stats is not None:  # Persist phase timers through the existing per-classifier metadata holder.
            training_ram_stats["training_time_s"] = training_time_seconds  # Store fit-only runtime for result rows.
            training_ram_stats["inference_time_s"] = (
                inference_time_seconds  # Store prediction-only runtime for result rows.
            )

        _runtime.log_training_phase(
            feature_set, "StackingClassifier", "Metrics", "Started", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual stacking metric computation as separate phase.
        acc, prec, rec, f1, fpr, fnr, macro_f1, per_class_f1 = _runtime.compute_classification_metrics(
            y_test, y_pred, class_labels=class_labels
        )  # Compute canonical metrics once from the existing prediction vector.
        _runtime.log_training_phase(
            feature_set, "StackingClassifier", "Metrics", "Completed", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual stacking metrics completion before reporting and persistence.

        human_time = _runtime.calculate_execution_time(
            elapsed_time
        )  # Convert elapsed duration to human-readable string using helper
        total_seconds = int(round(elapsed_time))  # Reuse elapsed_time as total seconds for reporting
        train_seconds = total_seconds if fit_model else 0  # Report zero training time for persisted-model evaluation.
        exec_seconds = total_seconds  # Reuse total seconds as execution time when only one timer exists
        evaluation_mode = None  # Initialize evaluation mode string from runtime config
        mode_raw = config.get("execution", {}).get(
            "execution_mode"
        )  # Obtain execution mode from runtime config if present
        if mode_raw:  # If an execution mode string exists in CONFIG
            evaluation_mode = mode_raw.replace("_", " ").title().replace(" ", "")  # Normalize to CamelCase style
        if evaluation_mode is None:  # If still not resolved
            evaluation_mode = "SeparateFiles"  # Default to SeparateFiles when unknown
        msg = (  # Report explicit averaging semantics.
            f"{_runtime.BackgroundColors.CYAN}StackingClassifier{_runtime.BackgroundColors.GREEN}: Mode"
            f" {_runtime.BackgroundColors.CYAN}{evaluation_mode}{_runtime.BackgroundColors.GREEN} | Weighted F1-Score"
            f" {_runtime.BackgroundColors.CYAN}{f1}{_runtime.BackgroundColors.GREEN} | Macro F1-Score:"
            f" {_runtime.BackgroundColors.CYAN}{macro_f1}{_runtime.BackgroundColors.GREEN} | Accuracy:"
            f" {_runtime.BackgroundColors.CYAN}{acc}{_runtime.BackgroundColors.GREEN} | Weighted Precision:"
            f" {_runtime.BackgroundColors.CYAN}{prec}{_runtime.BackgroundColors.GREEN} | Weighted Recall:"
            f" {_runtime.BackgroundColors.CYAN}{rec}{_runtime.BackgroundColors.GREEN} | FPR:"
            f" {_runtime.BackgroundColors.CYAN}{fpr}{_runtime.BackgroundColors.GREEN} | FNR:"
            f" {_runtime.BackgroundColors.CYAN}{fnr}{_runtime.BackgroundColors.GREEN} | Training Time:"
            f" {_runtime.BackgroundColors.CYAN}{int(train_seconds)}s{_runtime.BackgroundColors.GREEN} | Execution Time:"
            f" {_runtime.BackgroundColors.CYAN}{int(exec_seconds)}s{_runtime.BackgroundColors.GREEN} | Total Time:"
            f" {_runtime.BackgroundColors.CYAN}{human_time}{_runtime.BackgroundColors.GREEN}"
            f" ({_runtime.BackgroundColors.CYAN}{int(total_seconds)}s{
                _runtime.BackgroundColors.GREEN
            }){_runtime.Style.RESET_ALL}"
        )
        notification_origin = (
            "[COMPUTED] Model fitted and evaluated in this run"
            if fit_model
            else "[LOADED MODEL] Persisted model evaluated without fitting in this run"
        )  # Distinguish fitting from persisted-model evaluation
        notification_label = (
            notification_context or "StackingClassifier"
        )  # Preserve the exact evaluation identity when supplied
        telegram_msg = (  # Combine provenance, evaluation identity, and metrics
            f"{notification_origin} | {notification_label}\n{msg}"
        )
        report_evaluation(
            training_ram_stats, msg, telegram_msg, send=_runtime.send_telegram_message, bot=_runtime.TELEGRAM_BOT
        )

        return (
            acc,
            prec,
            rec,
            f1,
            fpr,
            fnr,
            int(round(elapsed_time)),
            y_pred,
            macro_f1,
            per_class_f1,
        )  # Preserve existing positions and append new metrics after predictions.
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def recover_cached_individual_classifier_result(
    cache_dict,
    execution_mode_str,
    data_source_label,
    experiment_mode,
    augmentation_ratio,
    attack_types_combined,
    feature_set_name,
    model_name,
    results_dict,
    current_combination,
    total_steps,
    progress_bar,
    hyperparameters_enabled=False,
    expected_n_features=None,
    expected_feature_names=None,
    expected_n_samples_train=None,
    expected_n_samples_test=None,
    pending_run_duration_tasks=None,
    *,
    _runtime,
):
    """
    Recover one cached individual-classifier result (if present), emit resume logs, and advance progress counters.

    :param cache_dict: Dictionary of cached result entries keyed by resume cache key.
    :param execution_mode_str: Current execution mode string used to build resume cache keys.
    :param data_source_label: Data source label used to build resume cache keys.
    :param experiment_mode: Experiment mode string used to build resume cache keys.
    :param augmentation_ratio: Augmentation ratio used to build resume cache keys.
    :param attack_types_combined: Attack types list for combined mode key disambiguation.
    :param feature_set_name: Current feature set name used to build resume cache keys.
    :param model_name: Current model name used to build resume cache keys.
    :param results_dict: Mutable result dictionary to receive recovered entries.
    :param current_combination: Current combination counter value.
    :param total_steps: Total number of evaluation steps for progress messaging.
    :param progress_bar: tqdm progress bar instance to advance when recovered.
    :param hyperparameters_enabled: Whether the active evaluation uses optimized hyperparameters.
    :param expected_n_features: Feature count required for safe cache recovery.
    :param expected_feature_names: Ordered feature names required for safe cache recovery.
    :param expected_n_samples_train: Training sample count required for safe cache recovery.
    :param expected_n_samples_test: Test sample count required for safe cache recovery.
    :return: Tuple (recovered, next_current_combination) where recovered indicates if cache was hit.
    """

    if not cache_dict:  # Skip recovery when cache dictionary is empty or unavailable
        return (False, current_combination)  # Signal no cache hit and unchanged counter

    resume_key = _runtime.build_resume_cache_key(
        execution_mode_str,
        data_source_label,
        experiment_mode,
        augmentation_ratio,
        attack_types_combined,
        feature_set_name,
        model_name,
        hyperparameters_enabled,
    )  # Build full resume cache key for this evaluation unit

    if resume_key not in cache_dict:  # Skip recovery when no cached result exists for this key
        return (False, current_combination)  # Signal cache miss and unchanged counter

    cached_result = cache_dict[resume_key]  # Retrieve cached result entry for this classifier
    cached_n_features = cached_result.get(
        "n_features", None
    )  # Read the feature count persisted with the cached evaluation.
    cached_feature_names = cached_result.get(
        "features_list", None
    )  # Read the ordered feature names persisted with the cached evaluation.
    cached_n_samples_train = cached_result.get("n_samples_train", None)  # Read the cached training sample count.
    cached_n_samples_test = cached_result.get("n_samples_test", None)  # Read the cached test sample count.
    normalized_expected_features = (
        [str(feature) for feature in expected_feature_names] if expected_feature_names is not None else None
    )  # Normalize active feature names for deterministic comparison.
    normalized_cached_features = (
        [str(feature) for feature in cached_feature_names] if isinstance(cached_feature_names, list) else None
    )  # Normalize cached feature names when the payload is a list.
    feature_count_matches = expected_n_features is None or (
        cached_n_features is not None and int(cached_n_features) == int(expected_n_features)
    )  # Require the active PCA dimensionality or subset width to match.
    feature_names_match = (
        normalized_expected_features is None or normalized_cached_features == normalized_expected_features
    )  # Require the exact ordered feature identity to match.
    train_count_matches = expected_n_samples_train is None or (
        cached_n_samples_train is not None and int(cached_n_samples_train) == int(expected_n_samples_train)
    )  # Require the active training sample count to match.
    test_count_matches = expected_n_samples_test is None or (
        cached_n_samples_test is not None and int(cached_n_samples_test) == int(expected_n_samples_test)
    )  # Require the active test sample count to match.

    if not all(
        (feature_count_matches, feature_names_match, train_count_matches, test_count_matches)
    ):  # Reject stale cache rows that share a broad resume key but represent different evaluated data.
        del cache_dict[resume_key]  # Remove the stale in-memory identity so the recomputed result can be persisted.
        differences = []
        for matches, label, saved, active in (
            (feature_count_matches, "feature count", cached_n_features, expected_n_features),
            (train_count_matches, "training rows", cached_n_samples_train, expected_n_samples_train),
            (test_count_matches, "test rows", cached_n_samples_test, expected_n_samples_test),
        ):
            if not matches:
                differences.append(f"{label}: saved={saved!r}, active={active!r}")
        if not feature_names_match:
            differences.append(
                f"ordered feature names: saved={normalized_cached_features!r}, active={normalized_expected_features!r}"
            )
        print(
            f"{_runtime.BackgroundColors.YELLOW}[RESUME] Ignored incompatible cached combination for"
            f" {_runtime.BackgroundColors.CYAN}{feature_set_name} - {model_name}{_runtime.BackgroundColors.YELLOW}:"
            " active shape or feature identity differs from saved partial progress"
            f" ({'; '.join(differences)}).{_runtime.Style.RESET_ALL}"
        )  # Explain exactly which evidence failed, without changing the acceptance policy.
        return (False, current_combination)  # Signal cache rejection without advancing the progress counter.

    results_dict[(feature_set_name, model_name)] = cached_result  # Reuse cached entry without recomputation
    from utils import provenance

    if provenance.enabled():
        provenance.record_cache_hit()
    combination_header = _runtime.build_telegram_combination_header(
        feature_set_name,
        model_name,
        augmentation_ratio,
        hyperparameters_enabled,
        experiment_run=cached_result.get("experiment_run"),
    )  # Build full recovered combination label
    print(
        f"{_runtime.BackgroundColors.YELLOW}[RESUME] Recovered combination {current_combination}/{total_steps}:"
        f" {combination_header} from saved partial progress (no recomputation performed).{_runtime.Style.RESET_ALL}"
    )  # Log recovered combination to stdout for visibility

    cached_msg, telegram_msg = _runtime.build_cached_telegram_result_messages(
        cached_result, feature_set_name, model_name, augmentation_ratio, hyperparameters_enabled, execution_mode_str
    )  # Build established recovered-result messages from the persisted row
    run_eta.remove_eta_pending_run_experiment_task(pending_run_duration_tasks, current_combination)
    print(cached_msg)  # Print a full metrics summary for the recovered cached classifier
    _runtime.send_telegram_message(
        _runtime.TELEGRAM_BOT, telegram_msg + run_eta.fields(run_eta.snapshot("Cache persistence", "Recovered"))
    )  # Send the provenance-aware recovered individual-classifier result

    progress_bar.update(1)  # Advance progress bar even for skipped cached evaluations
    current_combination += 1  # Advance the global combination counter for skipped evaluations

    return (True, current_combination)  # Signal cache hit and return updated counter


def schedule_cached_classifier_explainability(
    model_prototype,
    model_name,
    X_test,
    y_test,
    subset_feature_names,
    file,
    feature_set_name,
    execution_mode_str,
    attack_types_combined,
    experiment_mode,
    hyperparameters_enabled,
    config,
    source_files,
    target_column,
    input_feature_names,
    label_encoder,
    transformer,
    *,
    _runtime,
):
    """
    Run explainability for a cache-recovered result when its exact persisted model artifact is available.

    Metric cache rows do not contain fitted estimators. This helper validates and
    loads the corresponding model/preprocessing artifact through the same strict
    compatibility context used by fresh exports, then uses the ordinary
    synchronous/asynchronous explainability scheduler. Missing artifacts leave the
    recovered metrics intact and produce a factual skip warning.

    :param model_prototype: Configured estimator prototype used to validate persisted parameters.
    :param model_name: Classifier display name.
    :param X_test: Current original-test feature matrix in model feature order.
    :param y_test: Current original-test labels.
    :param subset_feature_names: Ordered model feature names.
    :param file: Dataset source path.
    :param feature_set_name: Active feature-set name without hyperparameter suffix.
    :param execution_mode_str: Separate-files or combined-files execution mode.
    :param attack_types_combined: Combined class scope when applicable.
    :param experiment_mode: Original-only or augmentation experiment mode.
    :param hyperparameters_enabled: Whether optimized parameters are active.
    :param config: Runtime configuration dictionary.
    :param source_files: Ordered original source files for artifact provenance.
    :param target_column: Positional target column name.
    :param input_feature_names: Ordered numeric schema before feature selection.
    :param label_encoder: Fitted label encoder for exact class ordering.
    :param transformer: Optional fitted PCA transformer.
    :return: Explainability dispatch dictionary, or a skipped outcome.
    """

    if (
        not config.get("explainability", {}).get("enabled", False) or experiment_mode != "original_only"
    ):  # Preserve the original-only explainability policy.
        return {
            "mode": "skipped",
            "reason": "explainability_disabled_or_non_original_experiment",
        }  # Return without touching persisted artifacts.
    artifact_feature_set = (  # Resolve the same model-export identity used by fresh results.
        f"{feature_set_name} - {'Optimized Hyperparameters' if hyperparameters_enabled else 'Default Hyperparameters'}"
    )
    dataset_name = (
        _runtime.build_filename_safe_dataset_identity(_runtime.resolve_canonical_dataset_identity(str(file), True))
        if execution_mode_str == "combined_files"
        else _runtime.os.path.basename(_runtime.os.path.dirname(file))
    )  # Resolve the existing model artifact dataset directory.
    try:  # Keep a metrics-cache recovery usable when its optional fitted artifact cannot be validated.
        artifact_context = _runtime.build_stacking_model_artifact_context(
            file,
            source_files,
            execution_mode_str,
            attack_types_combined,
            target_column,
            model_name,
            model_prototype,
            artifact_feature_set,
            input_feature_names,
            subset_feature_names,
            list(label_encoder.classes_),
            transformer,
            hyperparameters_enabled,
            _runtime.get_current_experiment_run(config),  # Include the active run in cache-recovered artifact identity.
            config.get("evaluation", {}).get(
                "random_state", 42
            ),  # Include the active seed in cache-recovered artifact identity.
        )  # Rebuild the exact compatibility identity before loading executable model state.
        artifact_bundle, rejection_reason = _runtime.load_existing_model_if_available(
            model_name, file, dataset_name, artifact_feature_set, artifact_context, config=config
        )  # Load only a fully compatible model/preprocessing bundle.
    except (
        Exception
    ) as artifact_error:  # An explainability artifact lookup must not invalidate already-recovered metrics.
        _exit_if_coordinator_memory_exhaustion()
        warning_message = (  # Build one factual cache-artifact warning.
            f"{_runtime.BackgroundColors.YELLOW}[RESUME] Explainability skipped for cached {model_name} -"
            f" {artifact_feature_set}: classifier artifact validation failed:"
            f" {artifact_error}.{_runtime.Style.RESET_ALL}"
        )
        _runtime.verbose_output(
            warning_message,
            warning_message,
            config=config,
            # Report the exact optional-artifact failure regardless of verbosity without retraining or changing cache
            # identity.
        )
        return {
            "mode": "skipped",
            "reason": f"classifier artifact validation failed: {artifact_error}",
        }  # Preserve the recovered classifier result.
    if artifact_bundle is None:  # A metrics-only cache hit cannot be explained without fitted model state.
        warning_message = (  # Build one factual missing-artifact warning.
            f"{_runtime.BackgroundColors.YELLOW}[RESUME] Explainability skipped for cached {model_name} -"
            f" {artifact_feature_set}: {rejection_reason}.{_runtime.Style.RESET_ALL}"
        )
        _runtime.verbose_output(
            warning_message,
            warning_message,
            config=config,
        )  # Preserve cached metrics while reporting the exact missing-artifact limitation regardless of verbosity.
        return {"mode": "skipped", "reason": rejection_reason}  # Return a structured non-failure outcome.
    return _runtime.schedule_explainability_job(
        artifact_bundle["model"],
        model_name,
        X_test,
        y_test,
        subset_feature_names,
        file,
        feature_set_name,
        execution_mode_str,
        config,
        experiment_mode,
        hyperparameters_enabled,
        training_ram_stats=None,
    )  # Reuse the ordinary scheduler; unavailable training RAM selects the safe synchronous path.


def run_individual_classifiers_for_feature_set(
    name,
    individual_models,
    X_train_df,
    y_train,
    X_test_df,
    y_test,
    X_test_subset,
    X_train_n_cols,
    file,
    execution_mode_str,
    attack_types_combined,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    hyperparams_map,
    scaler,
    label_encoder,
    transformer,
    input_feature_names,
    target_column,
    source_files,
    subset_feature_names,
    total_steps,
    current_combination,
    progress_bar,
    config=None,
    cache_dict=None,
    cache_ref_file=None,
    hyperparameters_enabled=False,
    train_row_metadata=None,
    test_row_metadata=None,
    preprocessing_time_s=None,
    pending_run_duration_tasks=None,
    *,
    _runtime,
):
    """
    Evaluates all individual classifiers for a feature set sequentially, collects results, and runs explainability.

    :param name: Name of the current feature set being evaluated
    :param individual_models: Dictionary mapping model names to model objects
    :param X_train_df: Training feature DataFrame with named columns
    :param y_train: Training target labels
    :param X_test_df: Test feature DataFrame with named columns
    :param y_test: Test target labels
    :param X_test_subset: Test feature array for explainability pipeline input
    :param X_train_n_cols: Number of training columns (features) used for result entry metadata
    :param file: Path to the dataset file for export and result metadata
    :param execution_mode_str: Execution mode string ('separate_files' or 'combined_files')
    :param attack_types_combined: List of attack types for combined files evaluation or None for separate files
        evaluation
    :param data_source_label: Label identifying the data source for result traceability
    :param experiment_id: Unique experiment identifier for traceability
    :param experiment_mode: Experiment mode string ('original_only' or 'original_training_augmented_testing')
    :param augmentation_ratio: Augmentation ratio float or None for original-only experiments
    :param hyperparams_map: Dictionary mapping model names to their hyperparameter dicts
    :param scaler: Fitted scaler used for dataset preprocessing
    :param label_encoder: Label encoder fitted on original training labels
    :param transformer: Optional PCA transformer fitted on original training features
    :param input_feature_names: Ordered numeric schema before preprocessing
    :param target_column: Positional target column name
    :param source_files: Ordered original source files used for model identity
    :param subset_feature_names: List of feature names for the current subset
    :param total_steps: Total number of evaluation steps for Telegram progress messages
    :param current_combination: Current combination index counter for progress messages
    :param progress_bar: tqdm progress bar to update after each model evaluation
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param cache_dict: Dictionary of previously cached results keyed by resume cache key for skip-if-cached logic.
    :param cache_ref_file: File path used when deriving the cache file location for atomic cache writes.
    :param preprocessing_time_s: Measured preprocessing seconds for this evaluation context.
    :param pending_run_duration_tasks: Mutable current-run pending task descriptors with resolved previous durations.
    :return: Tuple (results_dict, next_current_combination) where results_dict maps (name, model_name) to result entries
    """

    reservation = None
    experiment = ExitStack()
    training_ram_stats: EvaluationState | None = None
    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        progress_bar.set_description(
            f"{data_source_label} - {name} (Individual)"
        )  # Update progress bar description for individual model evaluations

        results_dict: dict[Any, Any] = {}  # Accumulate result entries for this feature set
        X_train_values = (
            X_train_df.to_numpy(copy=False) if hasattr(X_train_df, "to_numpy") else _runtime.np.asarray(X_train_df)
        )  # Reuse one no-copy train array view for all classifiers in this feature set
        X_test_values = (
            X_test_df.to_numpy(copy=False) if hasattr(X_test_df, "to_numpy") else _runtime.np.asarray(X_test_df)
        )  # Reuse one no-copy test array view for all classifiers in this feature set
        sequential_training_notifications = config.get("telegram", {}).get("enabled", True)
        rerun_training_tasks_by_global_id = _runtime.cast(
            _runtime.Dict[int, dict], {}
        )  # Store normal notification task records for this sequential feature loop.
        rerun_training_start_ids = _runtime.cast(
            _runtime.Set[int], set()
        )  # Store delivered start global IDs for this sequential feature loop.
        rerun_training_eta_ids = _runtime.cast(
            _runtime.Set[int], set()
        )  # Store delivered ETA global IDs for this sequential feature loop.
        rerun_training_unavailable_ids = _runtime.cast(
            _runtime.Set[int], set()
        )  # Store starts that began with unavailable ETA for this sequential feature loop.
        sequential_duration_tasks = []  # Store lightweight sequential task identities for historical duration lookup.
        for duration_index, duration_model_name in enumerate(
            individual_models.keys(), start=current_combination
        ):  # Build one task per pending sequential classifier.
            sequential_duration_tasks.append(
                {
                    "feature_set": name,
                    "global_id": duration_index,
                    "canonical_total": total_steps,
                    "total_combinations": total_steps,
                    "feature_local_position": duration_index,
                    "feature_local_total": total_steps,
                    "hyperparameters_enabled": bool(hyperparameters_enabled),
                    "augmentation_ratio": augmentation_ratio,
                    "classifier_name": duration_model_name,
                    "experiment_mode": experiment_mode,
                    "data_source_label": data_source_label,
                    "experiment_id": experiment_id,
                    "experiment_run": _runtime.get_current_experiment_run(config),
                    "execution_mode": execution_mode_str,
                    "dataset": file,
                    "expected_n_features": X_train_n_cols,
                    "expected_feature_names": list(subset_feature_names),
                    "expected_n_samples_train": (
                        None if _runtime.is_lstm_classifier_name(duration_model_name) else len(y_train)
                    ),
                    "expected_n_samples_test": (
                        None if _runtime.is_lstm_classifier_name(duration_model_name) else len(y_test)
                    ),
                    "requires_model_artifact": False,
                }
            )  # Store exact cache identity and observed current shapes.
        bind_task_models(
            sequential_duration_tasks,
            {hyperparameters_enabled: individual_models},
            _runtime.serialize_effective_estimator_parameters,
        )
        _runtime.annotate_previous_run_durations(
            sequential_duration_tasks, cache_ref_file or file, config, attack_types_combined, cache_dict
        )  # Resolve sequential historical labels once before this feature loop.
        sequential_duration_by_model = {
            task["classifier_name"]: task.get("previous_run_duration_label", "unavailable")
            for task in sequential_duration_tasks
        }  # Index labels by classifier name.
        sequential_estimates_by_model = {
            task["classifier_name"]: _runtime.resolve_pending_task_duration(task) for task in sequential_duration_tasks
        }
        pending_sequential_duration_tasks = [
            task
            for task in sequential_duration_tasks
            if _runtime.feature_process_cache_result(task, cache_dict, attack_types_combined) is None
        ]  # Keep only cache-miss work for pending-run ETA.
        active_pending_duration_tasks = (
            pending_run_duration_tasks if pending_run_duration_tasks is not None else pending_sequential_duration_tasks
        )  # Prefer run-wide pending state when caller supplies it.

        pending = run_eta.sequential_pending(_runtime, active_pending_duration_tasks)
        for task, (model_name, model) in zip(
            sequential_duration_tasks, individual_models.items(), strict=True
        ):  # Iterate over each individual model sequentially to prevent loky deadlock
            cache_train_count = (
                None if _runtime.is_lstm_classifier_name(model_name) else len(y_train)
            )  # LSTM cache rows use sequence counts unavailable until windowing.
            cache_test_count = (
                None if _runtime.is_lstm_classifier_name(model_name) else len(y_test)
            )  # Preserve exact row-count cache checks for non-LSTM models.
            key = _runtime.build_resume_cache_key(
                execution_mode_str,
                data_source_label,
                experiment_mode,
                augmentation_ratio,
                attack_types_combined,
                name,
                model_name,
                hyperparameters_enabled,
            )
            experiment.close()
            experiment.enter_context(scope(identity=encode(key), phase="evaluation"))
            experiment.enter_context(run_eta.experiment_progress(_runtime, task, pending))
            latest = cache_dict
            if isinstance(cache_dict, ResumeCache):
                reservation, latest = reserve_evaluation(task, cache_ref_file, config, attack_types_combined, _runtime)
            candidate = select_result(latest, key, task, sequence=_runtime.is_lstm_classifier_name(model_name))
            recovered, current_combination = _runtime.recover_cached_individual_classifier_result(
                {key: candidate} if candidate is not None else {},
                execution_mode_str,
                data_source_label,
                experiment_mode,
                augmentation_ratio,
                attack_types_combined,
                name,
                model_name,
                results_dict,
                current_combination,
                total_steps,
                progress_bar,
                hyperparameters_enabled=hyperparameters_enabled,
                expected_n_features=X_train_n_cols,
                expected_feature_names=subset_feature_names,
                expected_n_samples_train=cache_train_count,
                expected_n_samples_test=cache_test_count,
                pending_run_duration_tasks=active_pending_duration_tasks,
            )  # Recover only rows produced with the same active data shape and ordered features.
            if recovered:  # Skip recomputation when cache recovery succeeds
                if reservation is not None:
                    reservation.close()
                    reservation = None
                _runtime.log_training_phase(
                    name, model_name, "Cache persistence", "Recovered", hyperparameters_enabled, augmentation_ratio
                )  # Record contextual durable cache recovery without implying retraining.
                _runtime.schedule_cached_classifier_explainability(
                    model,
                    model_name,
                    X_test_subset,
                    y_test,
                    subset_feature_names,
                    file,
                    name,
                    execution_mode_str,
                    attack_types_combined,
                    experiment_mode,
                    hyperparameters_enabled,
                    config,
                    source_files,
                    target_column,
                    input_feature_names,
                    label_encoder,
                    transformer,
                )  # Explain the exact persisted classifier when its compatible artifact exists.
                continue  # Move to next model because this one has already been recovered
            _request_fit((name, hyperparameters_enabled, augmentation_ratio, model_name), X_train_values, X_test_values)
            eta_pending_run_experiments_label = pending()  # Include current classifier and later pending classifiers.
            _runtime.log_training_phase(
                name, model_name, "Model preparation", "Started", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual estimator cloning and artifact identity preparation.
            active_model = _runtime.clone(
                model
            )  # Clone the estimator prototype so fitted state is not retained across atomic classifiers
            model_X_train = X_train_values  # Default non-LSTM training matrix remains row-wise 2D.
            model_y_train = y_train  # Default non-LSTM training labels remain row-aligned.
            model_X_test = X_test_values  # Default non-LSTM testing matrix remains row-wise 2D.
            model_y_test = y_test  # Default non-LSTM testing labels remain row-aligned.
            sequence_metadata = None  # Store LSTM generation evidence only for sequence models.
            rf_array_dir = None
            rf_owned_arrays = []
            if (
                type(active_model) is _runtime.RandomForestClassifier
            ):  # Match sklearn's dense forest validation dtype before fitting.
                memory_cfg = config.get("stacking", {}).get("memory_management", {})
                if (
                    experiment_mode == "original_training_augmented_training"
                    and memory_cfg.get("spill_full_feature_arrays_after_full_eval", True)
                    and _runtime.get_array_nbytes(model_X_train)
                    >= int(memory_cfg.get("spill_min_array_nbytes", 1073741824) or 0)
                ):
                    rf_array_dir = _runtime.create_feature_process_temp_directory(file, config=config)
                    model_X_train = _runtime.copy_matrix(
                        model_X_train, _runtime.Path(rf_array_dir) / "train.dat", dtype=_runtime.np.float32
                    )
                    rf_owned_arrays.append(model_X_train)
                    model_X_test = _runtime.copy_matrix(
                        model_X_test, _runtime.Path(rf_array_dir) / "test.dat", dtype=_runtime.np.float32
                    )
                    rf_owned_arrays.append(model_X_test)
                else:
                    model_X_train = _runtime.np.asarray(model_X_train, dtype=_runtime.np.float32, order="C")
                    model_X_test = _runtime.np.asarray(model_X_test, dtype=_runtime.np.float32, order="C")
            if _runtime.is_lstm_classifier_name(
                model_name
            ):  # Convert only LSTM inputs after split, scaling, and feature selection.
                with indexed_sequences():
                    model_X_train, model_y_train, model_X_test, model_y_test, sequence_metadata = (
                        _runtime.prepare_lstm_sequence_evaluation_inputs(
                            active_model,
                            X_train_values,
                            y_train,
                            X_test_values,
                            y_test,
                            train_row_metadata,
                            test_row_metadata,
                        )
                    )  # Build verified partition-local sequence tensors.
            artifact_feature_set = (
                f"{name} - {'Optimized Hyperparameters' if hyperparameters_enabled else 'Default Hyperparameters'}"
                + (
                    f" - TrainAugmented@{int(augmentation_ratio * 100)}%"
                    if experiment_mode == "original_training_augmented_training" and augmentation_ratio is not None
                    else ""
                )
            )  # Isolate augmented-training model artifacts by exact ratio.
            dataset_name = (
                _runtime.build_filename_safe_dataset_identity(
                    _runtime.resolve_canonical_dataset_identity(str(file), True)
                )
                if execution_mode_str == "combined_files"
                else _runtime.os.path.basename(_runtime.os.path.dirname(file))
            )  # Resolve model export dataset folder by execution mode.
            artifact_context = _runtime.build_stacking_model_artifact_context(
                file,
                source_files,
                execution_mode_str,
                attack_types_combined,
                target_column,
                model_name,
                active_model,
                artifact_feature_set,
                input_feature_names,
                subset_feature_names,
                list(label_encoder.classes_),
                transformer,
                hyperparameters_enabled,
                _runtime.get_current_experiment_run(config),
                config.get("evaluation", {}).get("random_state", 42),
            )  # Build run-specific original-training artifact identity.
            combination_header = _runtime.build_telegram_combination_header(
                name,
                model_name,
                augmentation_ratio,
                hyperparameters_enabled,
                experiment_run=_runtime.get_current_experiment_run(config),
            )  # Build full progress label for this classifier
            progress_bar.set_description(
                combination_header
            )  # Update progress bar with the complete active configuration
            _runtime.sys.stdout.flush()  # Flush stdout before each classifier to ensure logs are visible under nohup
            training_eta_callback = _runtime.cast(
                _runtime.Optional[_runtime.Callable[[str, _runtime.Optional[float]], None]], None
            )  # Route sequential ETA only when its training start is eligible.
            if sequential_training_notifications:  # Reuse the worker catalog for every eligible sequential fit.
                rerun_training_task = {
                    "feature_set": name,
                    "classifier_name": model_name,
                    "augmentation_ratio": augmentation_ratio,
                    "hyperparameters_enabled": hyperparameters_enabled,
                    "experiment_run": _runtime.get_current_experiment_run(config),
                    "global_id": current_combination,
                    "feature_local_position": current_combination,
                    "feature_local_total": total_steps,
                    "total_combinations": total_steps,
                    "previous_run_duration_label": sequential_duration_by_model.get(model_name, "unavailable"),
                    "eta_pending_run_experiments_label": eta_pending_run_experiments_label,
                }  # Build the existing notification task shape from sequential context.
                rerun_training_tasks_by_global_id[current_combination] = (
                    rerun_training_task  # Register the task for normal sender lookup.
                )
                experiment.enter_context(
                    at_fit_entry(
                        partial(
                            _runtime.send_feature_process_training_start_notification,
                            {
                                "feature_set": name,
                                "global_id": current_combination,
                                "worker_resource_snapshot": _runtime.worker_instant_snapshot(),
                            },
                            rerun_training_tasks_by_global_id,
                            total_steps,
                            rerun_training_start_ids,
                            rerun_training_unavailable_ids,
                            {},
                        )
                    )
                )  # Send through the existing training-start sender.

                def send_rerun_training_eta(
                    eta_label: str, eta_seconds: float | None, task_global_id: int = current_combination
                ) -> None:  # Route factual ETA through the existing training-ETA sender.
                    _runtime.send_feature_process_training_eta_notification(
                        {
                            "feature_set": name,
                            "global_id": task_global_id,
                            "eta": eta_label,
                            "progress": run_eta.periodic_snapshot(),
                            "worker_resource_snapshot": _runtime.worker_instant_snapshot(),
                        },
                        rerun_training_tasks_by_global_id,
                        total_steps,
                        rerun_training_eta_ids,
                        rerun_training_unavailable_ids,
                    )  # Send through the existing training-ETA sender.

                training_eta_callback = (
                    send_rerun_training_eta  # Provide the callback object to the existing evaluator.
                )
            phase_params_digest = _runtime.get_classifier_params_digest(
                active_model
            )  # Build compact classifier parameter digest
            phase_cache_key = _runtime.build_resume_cache_key(
                execution_mode_str,
                data_source_label,
                experiment_mode,
                augmentation_ratio,
                attack_types_combined,
                name,
                model_name,
                hyperparameters_enabled,
            )  # Build cache identity source for diagnostics
            phase_cache_digest = _runtime.hashlib.sha256(
                _runtime.json.dumps(phase_cache_key, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()  # Build stable cache identity digest
            phase_metadata = {
                "dataset_identity": _runtime.os.path.basename(str(file)),
                "dataset_source": file,
                "experiment_run": _runtime.get_current_experiment_run(config),
                "execution_mode": execution_mode_str,
                "attack_scope": attack_types_combined,
                "data_source": data_source_label,
                "experiment_mode": experiment_mode,
                "augmentation_ratio": augmentation_ratio,
                "feature_set_name": name,
                "hyperparameter_mode": (
                    "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
                ),
                "classifier_name": model_name,
                "classifier_params_digest": phase_params_digest,
                "classifier_params_reference": f"sha256:{phase_params_digest.get('digest')}",
                "train_sample_count": len(model_y_train),
                "test_sample_count": len(model_y_test),
                "feature_count": X_train_n_cols,
                "n_jobs": _runtime.get_classifier_n_jobs(active_model),
                "cache_identity": phase_cache_digest,
                "cache_reference": cache_ref_file,
                "combination_index": current_combination,
                "total_combinations": total_steps,
                "sequence_metadata": sequence_metadata,
            }  # Build compact phase metadata for this classifier
            if _runtime.memory_watcher_enabled(
                config
            ):  # Add concrete matrix layout diagnostics only when the watcher is active
                phase_metadata.update(
                    _runtime.build_array_memory_metadata("X_train", X_train_values)
                )  # Record train matrix shape/dtype/layout
                phase_metadata.update(
                    _runtime.build_array_memory_metadata("X_test", X_test_values)
                )  # Record test matrix shape/dtype/layout
            _runtime.log_training_phase(
                name, model_name, "Model preparation", "Completed", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual preparation completion before blocking fit.
            _runtime.write_memory_phase_event(
                "before_classifier_fit", config=config, **phase_metadata, event_outcome="starting"
            )  # Publish classifier fit start
            training_ram_stats = EvaluationState()

            metrics = _runtime.evaluate_individual_classifier(
                active_model,  # Use the fitted clone for this atomic classifier.
                model_name,
                model_X_train,
                model_y_train,
                model_X_test,
                model_y_test,
                file,
                scaler,
                subset_feature_names,
                artifact_feature_set,  # Use the HP-specific artifact label.
                config=config,
                phase_metadata=phase_metadata,  # Pass compact watcher context into fit completion and error events
                # Capture per-classifier RAM statistics for explainability scheduling.
                training_ram_stats=training_ram_stats,
                notification_context=combination_header,  # Include the exact active combination in Telegram output
                # Pass authoritative hyperparameter mode into every training record.
                hyperparameters_enabled=hyperparameters_enabled,
                # Pass authoritative augmentation mode into every training record.
                augmentation_ratio=augmentation_ratio,
                # Provide sequential ETA routing only when start was eligible.
                training_eta_callback=training_eta_callback,
                estimated_training_seconds=sequential_estimates_by_model.get(
                    model_name
                ),  # Historical fit-to-metrics proxy; live units take precedence.
                # Prefix recurring training logs with feature-local combination identity.
                local_combination_index=current_combination,
                # Use the active feature-set combination count as the local denominator.
                local_combination_total=total_steps,
                previous_run_duration_label=sequential_duration_by_model.get(
                    model_name, "unavailable"
                ),  # Pass resolved historical duration to progress output.
                # Pass pending-run historical duration sum to progress output.
                eta_pending_run_experiments_label=eta_pending_run_experiments_label,
                class_labels=label_encoder.classes_,  # Use fitted encoder order for per-class F1 persistence.
            )  # Evaluate individual classifier sequentially using HP-isolated model artifact names
            _runtime.write_memory_phase_event(
                "after_prediction_and_metrics",
                config=config,
                **phase_metadata,
                accuracy=metrics[0],
                weighted_precision=metrics[1],
                weighted_recall=metrics[2],
                weighted_f1_score=metrics[3],
                macro_f1_score=metrics[8],
                event_outcome="metrics_completed",
            )  # Publish canonical prediction metrics.

            model_class = active_model.__class__.__name__  # Retrieve model class name for result entry
            effective_hyperparameters = _runtime.serialize_effective_estimator_parameters(
                active_model
            )  # Serialize effective estimator parameters after fitting.
            phase_runtime_fields = _runtime.build_runtime_phase_fields(
                config, name, model_name, hyperparameters_enabled, preprocessing_time_s, training_ram_stats
            )  # Build phase runtime fields before immediate cache persistence.
            result_entry = _runtime.build_classifier_result_entry(
                model_class,
                file,
                execution_mode_str,
                attack_types_combined,
                name,
                "Individual",
                model_name,
                data_source_label,
                experiment_id,
                experiment_mode,
                augmentation_ratio,
                X_train_n_cols,
                len(model_y_train),
                len(model_y_test),
                metrics,
                subset_feature_names,
                hyperparams_map=hyperparams_map,
                hyperparameters_enabled=hyperparameters_enabled,
                effective_hyperparameters=effective_hyperparameters,
                experiment_run=_runtime.get_current_experiment_run(
                    config
                ),  # Persist the active run on individual result rows.
                # Persist phase-separated runtime fields in the same atomic row.
                phase_runtime_fields=phase_runtime_fields,
            )  # Build standardized result entry for this individual classifier
            _runtime.write_memory_phase_event(
                "before_cache_persist", config=config, **phase_metadata, event_outcome="starting"
            )  # Publish cache persistence start
            _runtime.log_training_phase(
                name, model_name, "Cache persistence", "Started", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual result cache persistence separately from training.
            _runtime.persist_cache_result_entry(
                cache_ref_file, result_entry, cache_dict, config=config
            )  # Persist this atomic classifier result immediately and register its resume identity
            if reservation is not None:
                reservation.close()
                reservation = None
            _runtime.remove_eta_pending_run_experiment_task(
                active_pending_duration_tasks, current_combination
            )  # Remove persisted work from future pending-run ETA.
            training_ram_stats.publish()
            retention_matrix_prefix = _runtime.persist_per_run_confusion_matrix_artifacts_safely(
                result_entry, model_y_test, metrics[7], label_encoder.classes_, cache_ref_file, config
            )  # Persist all four per-run matrices from the existing prediction vector.
            _runtime.notify_new_best_result_if_applicable(
                result_entry, model_y_test, metrics[7], label_encoder.classes_, cache_ref_file, config
            )  # Persist exact evaluation evidence only after durable cache and authoritative new-best comparison.
            _runtime.log_training_phase(
                name, model_name, "Cache persistence", "Completed", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual durable cache completion before artifact export.
            _runtime.write_memory_phase_event(
                "after_cache_persist", config=config, **phase_metadata, event_outcome="persisted"
            )  # Publish cache persistence completion

            results_dict[(name, model_name)] = (
                result_entry  # Store result keyed by feature set and model only after durable cache verification
            )

            if _runtime.should_export_completed_classifier(config, result_entry, retention_matrix_prefix):
                _runtime.log_training_phase(
                    name, model_name, "Model export", "Started", hyperparameters_enabled, augmentation_ratio
                )  # Mark contextual fitted artifact export separately from cache persistence.
                exported_model_path = _runtime.export_model_and_scaler(
                    active_model,
                    scaler,
                    dataset_name,
                    model_name,
                    feature_set=artifact_feature_set,
                    dataset_csv_path=file,
                    config=config,
                    artifact_context=artifact_context,
                    label_encoder=label_encoder,
                    transformer=transformer,
                )  # Atomically persist the original-trained classifier and fitted preprocessing.
                _runtime.persist_exported_model_filename(
                    cache_ref_file, result_entry, cache_dict, exported_model_path, config=config
                )  # Atomically replace the exact persisted row with the successful export basename.
                _runtime.log_training_phase(
                    name, model_name, "Model export", "Completed", hyperparameters_enabled, augmentation_ratio
                )  # Mark contextual model export completion before explainability scheduling.
            pass  # Verify removal of duplicate individual model accuracy print
            progress_bar.update(1)  # Advance progress bar by one step

            _runtime.write_memory_phase_event(
                "before_explainability_schedule", config=config, **phase_metadata, event_outcome="starting"
            )  # Publish explainability scheduling start
            _runtime.log_training_phase(
                name, model_name, "Explainability", "Started", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual explainability dispatch as separate combination phase.
            explainability_outcome = "skipped"  # Track explainability scheduling outcome
            if (
                config.get("explainability", {}).get("enabled", False) and experiment_mode == "original_only"
            ):  # Only queue explainability on original data
                try:  # Attempt to dispatch explainability for this model.
                    explainability_dispatch = _runtime.schedule_explainability_job(
                        active_model,
                        model_name,
                        model_X_test if _runtime.is_lstm_classifier_name(model_name) else X_test_subset,
                        model_y_test,
                        subset_feature_names,
                        file,
                        name,
                        execution_mode_str,
                        config,
                        experiment_mode,
                        hyperparameters_enabled,
                        training_ram_stats=training_ram_stats,
                    )  # Dispatch explainability according to RAM-gated process policy.
                    explainability_outcome = (
                        f"scheduled:{explainability_dispatch.get('mode', 'none')}"
                        if isinstance(explainability_dispatch, dict)
                        else "scheduled:none"
                    )  # Track selected explainability execution mode.
                except Exception as e:  # If explainability queueing fails
                    explainability_outcome = f"failed:{e}"  # Track explainability scheduling failure
                    _runtime.verbose_output(
                        f"{_runtime.BackgroundColors.YELLOW}Explainability failed for {model_name}:"
                        f" {e}{_runtime.Style.RESET_ALL}",
                        config=config,
                    )  # Log explainability failure before propagation.
                    _runtime.log_training_phase(
                        name, model_name, "Explainability", "Failed", hyperparameters_enabled, augmentation_ratio
                    )  # Record contextual explainability dispatch failure before preserving exception.
                    raise  # Preserve explainability failure propagation.
            _runtime.log_training_phase(
                name,
                model_name,
                "Explainability",
                explainability_outcome.capitalize(),
                hyperparameters_enabled,
                augmentation_ratio,
            )  # Report contextual truthful explainability dispatch status.
            _runtime.write_memory_phase_event(
                "after_explainability_schedule", config=config, **phase_metadata, event_outcome=explainability_outcome
            )  # Publish explainability scheduling completion

            current_combination += 1  # Advance the global combination counter
            _runtime.write_memory_phase_event(
                "before_memory_cleanup", config=config, **phase_metadata, event_outcome="starting"
            )  # Publish per-classifier cleanup start
            if _runtime.is_disk_forest(active_model):
                active_model.estimators_.close()
            if rf_array_dir is not None:
                _runtime.cleanup_feature_process_directory(rf_array_dir, rf_owned_arrays)
                rf_array_dir = None
            training_ram_stats = None
            active_model = artifact_context = metrics = model_X_train = model_X_test = (
                None  # Release fitted estimator and per-classifier inputs before the next fit.
            )
            _runtime.gc.collect()  # Reclaim estimator-owned memory before the next atomic classifier
            _runtime.write_memory_phase_event(
                "after_memory_cleanup", config=config, **phase_metadata, event_outcome="completed"
            )  # Publish per-classifier cleanup completion

        X_train_values = X_test_values = None  # Drop local array views before returning feature-set results
        return (results_dict, current_combination)  # Return accumulated results and updated combination counter
    except Exception as e:
        try:
            if locals().get("rf_array_dir") is not None:
                _runtime.cleanup_feature_process_directory(rf_array_dir, rf_owned_arrays)
            if "active_model" in locals():  # Release any partially fitted estimator before re-raising
                if _runtime.is_disk_forest(active_model):
                    active_model.estimators_.close()
                active_model = None
            if "metrics" in locals():  # Release metric tuple if the failure happened after evaluation
                metrics = None
            if "training_ram_stats" in locals():  # Release classifier RAM statistics if allocated before failure
                training_ram_stats = None
            if "X_train_values" in locals():  # Release train array view held by this function frame
                X_train_values = None
            if "X_test_values" in locals():  # Release test array view held by this function frame
                X_test_values = None
            if "model_X_train" in locals():  # Release classifier-specific training input after a failure.
                model_X_train = None
            if "model_X_test" in locals():  # Release classifier-specific test input after a failure.
                model_X_test = None
            _runtime.gc.collect()  # Reclaim any released estimator-owned memory before error reporting
        except Exception:
            pass  # Do not mask the primary failure
        print(str(e))
        raise
    finally:
        experiment.close()
        if reservation is not None:
            reservation.close()


def run_stacking_evaluation_for_feature_set(
    name,
    stacking_model,
    X_train_df,
    y_train,
    X_test_df,
    y_test,
    X_test_subset,
    X_train_n_cols,
    file,
    execution_mode_str,
    attack_types_combined,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    scaler,
    label_encoder,
    transformer,
    input_feature_names,
    target_column,
    source_files,
    subset_feature_names,
    total_steps,
    current_combination,
    progress_bar,
    config=None,
    cache_dict=None,
    cache_ref_file=None,
    hyperparameters_enabled=False,
    preprocessing_time_s=None,
    pending_run_duration_tasks=None,
    *,
    _runtime,
):
    """
    Evaluates the stacking classifier for one feature set, exports the model, generates metric plots, and returns the
    result entry.

    :param name: Name of the current feature set being evaluated
    :param stacking_model: Unfitted stacking classifier prototype
    :param X_train_df: Training feature DataFrame with named columns
    :param y_train: Training target labels
    :param X_test_df: Test feature DataFrame with named columns
    :param y_test: Test target labels
    :param X_test_subset: Test feature array for explainability pipeline input
    :param X_train_n_cols: Number of training columns used for result entry metadata
    :param file: Path to the dataset file for export and result metadata
    :param execution_mode_str: Execution mode string ('separate_files' or 'combined_files')
    :param attack_types_combined: List of attack types for combined files evaluation or None for separate files
        evaluation
    :param data_source_label: Label identifying the data source for result traceability
    :param experiment_id: Unique experiment identifier for traceability
    :param experiment_mode: Experiment mode string ('original_only' or 'original_training_augmented_testing')
    :param augmentation_ratio: Augmentation ratio float or None for original-only experiments
    :param scaler: Fitted scaler used for dataset preprocessing
    :param label_encoder: Label encoder fitted on original training labels
    :param transformer: Optional PCA transformer fitted on original training features
    :param input_feature_names: Ordered numeric schema before preprocessing
    :param target_column: Positional target column name
    :param source_files: Ordered original source files used for model identity
    :param subset_feature_names: List of feature names for the current subset
    :param total_steps: Total number of evaluation steps for Telegram progress messages
    :param current_combination: Current combination index counter for progress messages
    :param progress_bar: tqdm progress bar to update after stacking evaluation
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param cache_dict: Dictionary of previously cached results keyed by resume cache key for skip-if-cached logic.
    :param cache_ref_file: File path used when deriving the cache file location for atomic cache writes.
    :param preprocessing_time_s: Measured preprocessing seconds for this evaluation context.
    :param pending_run_duration_tasks: Mutable current-run pending task descriptors with resolved previous durations.
    :return: Tuple (stacking_result_entry, next_current_combination) where stacking_result_entry is the standardized
        result dict
    """

    from utils.stacking.selection_validation import check_ensemble_projection
    from utils.stacking.hpo_destination import check_tuned_ensemble

    check_tuned_ensemble(hyperparameters_enabled, _runtime.CONFIG if config is None else config)
    check_ensemble_projection(name, _runtime.CONFIG if config is None else config)
    reservation = None
    experiment = ExitStack()
    stacking_ram_stats: EvaluationState | None = None
    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        resume_key = _runtime.build_resume_cache_key(
            execution_mode_str,
            data_source_label,
            experiment_mode,
            augmentation_ratio,
            attack_types_combined,
            name,
            "StackingClassifier",
            hyperparameters_enabled,
        )  # Build the full resume cache key for the stacking classifier
        experiment.enter_context(scope(identity=encode(resume_key), phase="evaluation"))
        stacking_duration_task = {
            "feature_set": name,
            "global_id": current_combination,
            "canonical_total": total_steps,
            "total_combinations": total_steps,
            "feature_local_position": current_combination,
            "feature_local_total": total_steps,
            "hyperparameters_enabled": bool(hyperparameters_enabled),
            "augmentation_ratio": augmentation_ratio,
            "classifier_name": "StackingClassifier",
            "experiment_mode": experiment_mode,
            "data_source_label": data_source_label,
            "experiment_id": experiment_id,
            "experiment_run": _runtime.get_current_experiment_run(config),
            "execution_mode": execution_mode_str,
            "dataset": file,
            "expected_n_features": X_train_n_cols,
            "expected_feature_names": list(subset_feature_names),
            "expected_n_samples_train": len(y_train),
            "expected_n_samples_test": len(y_test),
            "requires_model_artifact": False,
        }  # Store exact stacking cache identity and observed current shapes.
        active_pending_duration_tasks = (
            pending_run_duration_tasks if pending_run_duration_tasks is not None else [stacking_duration_task]
        )  # Prefer run-wide pending state when caller supplies it.
        pending = run_eta.sequential_pending(_runtime, active_pending_duration_tasks)
        experiment.enter_context(
            run_eta.experiment_progress(
                _runtime,
                stacking_duration_task,
                pending,
            )
        )
        if cache_dict or isinstance(cache_dict, ResumeCache):
            expected = {
                "experiment_run": _runtime.get_current_experiment_run(config),
                "dataset": file,
                "feature_set": name,
                "classifier_name": "StackingClassifier",
                "hyperparameters_enabled": hyperparameters_enabled,
                "expected_n_features": X_train_n_cols,
                "expected_feature_names": list(subset_feature_names),
                "expected_n_samples_train": len(y_train),
                "expected_n_samples_test": len(y_test),
            }
            bind_task_models(
                [expected],
                {hyperparameters_enabled: {"StackingClassifier": stacking_model}},
                _runtime.serialize_effective_estimator_parameters,
            )
            latest = cache_dict
            if isinstance(cache_dict, ResumeCache):
                expected.update(
                    execution_mode=execution_mode_str,
                    data_source_label=data_source_label,
                    experiment_mode=experiment_mode,
                    augmentation_ratio=augmentation_ratio,
                )
                reservation, latest = reserve_evaluation(
                    expected, cache_ref_file, config, attack_types_combined, _runtime
                )
            cached_result = select_result(latest, resume_key, expected)
            if cached_result is not None:
                combination_header = _runtime.build_telegram_combination_header(
                    name,
                    "StackingClassifier",
                    augmentation_ratio,
                    hyperparameters_enabled,
                    experiment_run=cached_result.get("experiment_run"),
                )  # Build full recovered stacking combination label
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[RESUME] Recovered combination"
                    f" {current_combination}/{total_steps}: {combination_header} from saved partial progress (no"
                    f" recomputation performed).{_runtime.Style.RESET_ALL}"
                )  # Log recovered stacking combination to stdout for visibility

                cached_msg, telegram_msg = _runtime.build_cached_telegram_result_messages(
                    cached_result,
                    name,
                    "StackingClassifier",
                    augmentation_ratio,
                    hyperparameters_enabled,
                    execution_mode_str,
                )  # Build established recovered stacking messages from the persisted row
                _runtime.remove_eta_pending_run_experiment_task(active_pending_duration_tasks, current_combination)
                print(cached_msg)  # Print a full metrics summary for the recovered cached stacking classifier
                _runtime.send_telegram_message(
                    _runtime.TELEGRAM_BOT,
                    telegram_msg + run_eta.fields(run_eta.snapshot("Cache persistence", "Recovered")),
                )  # Send the provenance-aware recovered stacking-classifier result

                progress_bar.update(1)  # Advance progress bar even for skipped cached evaluations
                current_combination += 1  # Advance the global combination counter for skipped evaluations
                _runtime.log_training_phase(
                    name,
                    "StackingClassifier",
                    "Cache persistence",
                    "Recovered",
                    hyperparameters_enabled,
                    augmentation_ratio,
                )  # Record contextual durable stacking cache recovery without retraining.
                _runtime.schedule_cached_classifier_explainability(
                    stacking_model,
                    "StackingClassifier",
                    X_test_subset,
                    y_test,
                    subset_feature_names,
                    file,
                    name,
                    execution_mode_str,
                    attack_types_combined,
                    experiment_mode,
                    hyperparameters_enabled,
                    config,
                    source_files,
                    target_column,
                    input_feature_names,
                    label_encoder,
                    transformer,
                )  # Explain the exact persisted stacking model when its compatible artifact exists.
                return (
                    cached_result,
                    current_combination,
                )  # Return the cached stacking result entry without re-running the evaluation

        _runtime.annotate_previous_run_durations(
            [stacking_duration_task], cache_ref_file or file, config, attack_types_combined, cache_dict
        )  # Resolve stacking historical label once before this fit.
        previous_stacking_duration_label = stacking_duration_task.get(
            "previous_run_duration_label", "unavailable"
        )  # Read immutable display label for progress output.
        _request_fit((name, hyperparameters_enabled, augmentation_ratio, "StackingClassifier"), X_train_df, X_test_df)
        _runtime.log_training_phase(
            name, "StackingClassifier", "Model preparation", "Started", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual stacking clone and artifact identity preparation.
        active_stacking_model = _runtime.clone(
            stacking_model
        )  # Isolate fitted stacking state to this atomic feature-set evaluation.

        try:  # Attempt to obtain a compact snapshot of stacking model parameters for logging
            params_raw = (
                active_stacking_model.get_params() if hasattr(active_stacking_model, "get_params") else {}
            )  # Get model parameters when available
        except Exception:  # On any error retrieving params
            _exit_if_coordinator_memory_exhaustion()
            params_raw = {}  # Fallback to empty dict when parameters cannot be read

        try:  # Build a compact, truncated string representation of parameters for safe printing
            items = list(params_raw.items())[:6]  # Limit to first N items to avoid excessive output
            params_snapshot = ", ".join(f"{k}={v}" for k, v in items)  # Join key=value pairs for display
            if len(params_snapshot) > 240:  # Truncate overly long snapshots for readability
                params_snapshot = params_snapshot[:237] + "..."  # Truncate and append ellipsis
        except Exception:  # On failure during snapshot formatting
            _exit_if_coordinator_memory_exhaustion()
            params_snapshot = ""  # Use empty string when formatting fails

        print(
            f"  {_runtime.BackgroundColors.GREEN}Training {_runtime.BackgroundColors.CYAN}Stacking"
            f" Classifier{_runtime.BackgroundColors.GREEN}...{_runtime.Style.RESET_ALL} Params: {params_snapshot}"
        )  # Announce the start of stacking classifier training and evaluation with compact parameter snapshot
        combination_header = _runtime.build_telegram_combination_header(
            name,
            "StackingClassifier",
            augmentation_ratio,
            hyperparameters_enabled,
            experiment_run=_runtime.get_current_experiment_run(config),
        )  # Build full progress label for stacking classifier
        progress_bar.set_description(combination_header)  # Update progress bar with the complete active configuration

        phase_params_digest = _runtime.get_classifier_params_digest(
            active_stacking_model
        )  # Build compact stacking parameter digest
        phase_cache_key = _runtime.build_resume_cache_key(
            execution_mode_str,
            data_source_label,
            experiment_mode,
            augmentation_ratio,
            attack_types_combined,
            name,
            "StackingClassifier",
            hyperparameters_enabled,
        )  # Build stacking cache identity source for diagnostics
        phase_cache_digest = _runtime.hashlib.sha256(
            _runtime.json.dumps(phase_cache_key, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()  # Build stable stacking cache identity digest
        phase_metadata = {
            "dataset_identity": _runtime.os.path.basename(str(file)),
            "dataset_source": file,
            "experiment_run": _runtime.get_current_experiment_run(config),
            "execution_mode": execution_mode_str,
            "attack_scope": attack_types_combined,
            "data_source": data_source_label,
            "experiment_mode": experiment_mode,
            "augmentation_ratio": augmentation_ratio,
            "feature_set_name": name,
            "hyperparameter_mode": (
                "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
            ),
            "classifier_name": "StackingClassifier",
            "classifier_params_digest": phase_params_digest,
            "classifier_params_reference": f"sha256:{phase_params_digest.get('digest')}",
            "train_sample_count": len(y_train),
            "test_sample_count": len(y_test),
            "feature_count": X_train_n_cols,
            "n_jobs": _runtime.get_classifier_n_jobs(active_stacking_model),
            "cache_identity": phase_cache_digest,
            "cache_reference": cache_ref_file,
            "combination_index": current_combination,
            "total_combinations": total_steps,
        }  # Build compact phase metadata for stacking
        _runtime.log_training_phase(
            name, "StackingClassifier", "Model preparation", "Completed", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual preparation completion before blocking stacking fit.
        _runtime.write_memory_phase_event(
            "before_classifier_fit", config=config, **phase_metadata, event_outcome="starting"
        )  # Publish stacking fit start
        stacking_ram_stats = EvaluationState()
        training_eta_callback = _runtime.cast(
            _runtime.Optional[_runtime.Callable[[str, _runtime.Optional[float]], None]], None
        )  # Route sequential stacking ETA only when its training start is eligible.
        eta_pending_stacking_label = pending()  # Include current stacking task until persistence completes.
        if config.get("telegram", {}).get("enabled", True):  # Match worker start/ETA coverage for real sequential fits.
            rerun_training_task = {
                "feature_set": name,
                "classifier_name": "StackingClassifier",
                "augmentation_ratio": augmentation_ratio,
                "hyperparameters_enabled": hyperparameters_enabled,
                "experiment_run": _runtime.get_current_experiment_run(config),
                "global_id": current_combination,
                "feature_local_position": current_combination,
                "feature_local_total": total_steps,
                "total_combinations": total_steps,
                "previous_run_duration_label": previous_stacking_duration_label,
                "eta_pending_run_experiments_label": eta_pending_stacking_label,
            }  # Build the existing notification task shape from sequential context.
            rerun_training_tasks_by_global_id = _runtime.cast(
                _runtime.Dict[int, dict], {current_combination: rerun_training_task}
            )  # Register the task for normal sender lookup.
            rerun_training_start_ids = _runtime.cast(
                _runtime.Set[int], set()
            )  # Store delivered start global IDs for this stacking fit.
            rerun_training_eta_ids = _runtime.cast(
                _runtime.Set[int], set()
            )  # Store delivered ETA global IDs for this stacking fit.
            rerun_training_unavailable_ids = _runtime.cast(
                _runtime.Set[int], set()
            )  # Store starts that began with unavailable ETA for this stacking fit.
            experiment.enter_context(
                at_fit_entry(
                    partial(
                        _runtime.send_feature_process_training_start_notification,
                        {
                            "feature_set": name,
                            "global_id": current_combination,
                            "worker_resource_snapshot": _runtime.worker_instant_snapshot(),
                        },
                        rerun_training_tasks_by_global_id,
                        total_steps,
                        rerun_training_start_ids,
                        rerun_training_unavailable_ids,
                        {},
                    )
                )
            )  # Send through the existing training-start sender.

            def send_rerun_stacking_training_eta(
                eta_label: str, eta_seconds: float | None, task_global_id: int = current_combination
            ) -> None:  # Route factual ETA through the existing training-ETA sender.
                _runtime.send_feature_process_training_eta_notification(
                    {
                        "feature_set": name,
                        "global_id": task_global_id,
                        "eta": eta_label,
                        "progress": run_eta.periodic_snapshot(),
                        "worker_resource_snapshot": _runtime.worker_instant_snapshot(),
                    },
                    rerun_training_tasks_by_global_id,
                    total_steps,
                    rerun_training_eta_ids,
                    rerun_training_unavailable_ids,
                )  # Send through the existing training-ETA sender.

            training_eta_callback = (
                send_rerun_stacking_training_eta  # Provide the callback object to the existing evaluator.
            )

        stacking_metrics = _runtime.evaluate_stacking_classifier(
            active_stacking_model,
            X_train_df,
            y_train,
            X_test_df,
            y_test,
            config=config,
            training_ram_stats=stacking_ram_stats,
            notification_context=combination_header,
            feature_set=name,
            hyperparameters_enabled=hyperparameters_enabled,
            augmentation_ratio=augmentation_ratio,
            training_eta_callback=training_eta_callback,
            local_combination_index=current_combination,
            local_combination_total=total_steps,
            previous_run_duration_label=previous_stacking_duration_label,
            eta_pending_run_experiments_label=eta_pending_stacking_label,
            class_labels=label_encoder.classes_,
            estimated_training_seconds=_runtime.resolve_pending_task_duration(
                stacking_duration_task
            ),  # Include exact active combination metadata and encoder order.
        )  # Evaluate stacking model with DataFrames and retrieve metrics tuple
        _runtime.write_memory_phase_event(
            "after_classifier_fit", config=config, **phase_metadata, event_outcome="fit_and_prediction_completed"
        )  # Publish stacking fit completion
        _runtime.write_memory_phase_event(
            "after_prediction_and_metrics",
            config=config,
            **phase_metadata,
            accuracy=stacking_metrics[0],
            weighted_precision=stacking_metrics[1],
            weighted_recall=stacking_metrics[2],
            weighted_f1_score=stacking_metrics[3],
            macro_f1_score=stacking_metrics[8],
            event_outcome="metrics_completed",
        )  # Publish canonical stacking metrics.

        s_y_pred = (
            stacking_metrics[7] if len(stacking_metrics) > 7 else None
        )  # Extract stacking predictions from metrics tuple for plot generation

        phase_runtime_fields = _runtime.build_runtime_phase_fields(
            config, name, "StackingClassifier", hyperparameters_enabled, preprocessing_time_s, stacking_ram_stats
        )  # Build phase runtime fields before immediate cache persistence.
        stacking_result_entry = _runtime.build_classifier_result_entry(
            active_stacking_model.__class__.__name__,
            file,
            execution_mode_str,
            attack_types_combined,
            name,
            "Stacking",
            "StackingClassifier",
            data_source_label,
            experiment_id,
            experiment_mode,
            augmentation_ratio,
            X_train_n_cols,
            len(y_train),
            len(y_test),
            stacking_metrics,
            subset_feature_names,
            hyperparameters_enabled=hyperparameters_enabled,
            effective_hyperparameters=_runtime.serialize_effective_estimator_parameters(active_stacking_model),
            experiment_run=_runtime.get_current_experiment_run(
                config
            ),  # Persist the active run on stacking result rows.
            phase_runtime_fields=phase_runtime_fields,  # Persist phase-separated runtime fields in the same atomic row.
        )  # Build standardized result entry for the stacking classifier

        _runtime.write_memory_phase_event(
            "before_cache_persist", config=config, **phase_metadata, event_outcome="starting"
        )  # Publish stacking cache persistence start
        _runtime.log_training_phase(
            name, "StackingClassifier", "Cache persistence", "Started", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual stacking cache persistence separately from training.
        _runtime.persist_cache_result_entry(
            cache_ref_file, stacking_result_entry, cache_dict, config=config
        )  # Persist this atomic stacking result immediately and register its resume identity
        try:  # Attempt to generate metric plots for stacking model
            file_path_obj = _runtime.Path(file)  # Create Path object for the dataset file
            feature_analysis_dir = (
                file_path_obj.parent / "Feature_Analysis"
            )  # Build Feature_Analysis directory path for outputs
            stacking_output_dir = _runtime.get_stacking_output_dir(
                str(file_path_obj), config
            )  # Get stacking output directory path from config
            _runtime.generate_and_save_metric_plots(
                y_test, s_y_pred, config.get("stacking", {}), stacking_output_dir
            )  # Generate and save metric plots to stacking output directory
        except Exception:  # If metric plot generation fails
            _exit_if_coordinator_memory_exhaustion()
            pass  # Continue without plotting

        _runtime.remove_eta_pending_run_experiment_task(
            active_pending_duration_tasks, current_combination
        )  # Remove persisted stacking work from future pending-run ETA.
        stacking_ram_stats.publish()
        retention_matrix_prefix = _runtime.persist_per_run_confusion_matrix_artifacts_safely(
            stacking_result_entry, y_test, s_y_pred, label_encoder.classes_, cache_ref_file, config
        )  # Persist all four per-run matrices from the existing stacking prediction vector.
        _runtime.notify_new_best_result_if_applicable(
            stacking_result_entry, y_test, s_y_pred, label_encoder.classes_, cache_ref_file, config
        )  # Persist exact stacking evidence only after durable cache and authoritative new-best comparison.
        _runtime.log_training_phase(
            name, "StackingClassifier", "Cache persistence", "Completed", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual durable stacking cache completion before artifact export.
        _runtime.write_memory_phase_event(
            "after_cache_persist", config=config, **phase_metadata, event_outcome="persisted"
        )  # Publish stacking cache persistence completion

        dataset_name = (
            _runtime.build_filename_safe_dataset_identity(_runtime.resolve_canonical_dataset_identity(str(file), True))
            if execution_mode_str == "combined_files"
            else _runtime.os.path.basename(_runtime.os.path.dirname(file))
        )  # Resolve stacking export dataset folder by execution mode.
        artifact_feature_set = (
            f"{name} - {'Optimized Hyperparameters' if hyperparameters_enabled else 'Default Hyperparameters'}"
            + (
                f" - TrainAugmented@{int(augmentation_ratio * 100)}%"
                if experiment_mode == "original_training_augmented_training" and augmentation_ratio is not None
                else ""
            )
        )  # Isolate augmented-training stacking artifacts by exact ratio.
        artifact_context = _runtime.build_stacking_model_artifact_context(
            file,
            source_files,
            execution_mode_str,
            attack_types_combined,
            target_column,
            "StackingClassifier",
            active_stacking_model,
            artifact_feature_set,
            input_feature_names,
            subset_feature_names,
            list(label_encoder.classes_),
            transformer,
            hyperparameters_enabled,
            _runtime.get_current_experiment_run(config),
            config.get("evaluation", {}).get("random_state", 42),
        )  # Build run-specific original-training artifact identity.
        if _runtime.should_export_completed_classifier(config, stacking_result_entry, retention_matrix_prefix):
            _runtime.log_training_phase(
                name, "StackingClassifier", "Model export", "Started", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual fitted stacking export separately from cache persistence.
            exported_model_path = _runtime.export_model_and_scaler(
                active_stacking_model,
                scaler,
                dataset_name,
                "StackingClassifier",
                feature_set=artifact_feature_set,
                dataset_csv_path=file,
                config=config,
                artifact_context=artifact_context,
                label_encoder=label_encoder,
                transformer=transformer,
            )  # Atomically persist fitted stacking and preprocessing.
            _runtime.persist_exported_model_filename(
                cache_ref_file, stacking_result_entry, cache_dict, exported_model_path, config=config
            )  # Atomically replace the exact persisted stacking row with the successful export basename.
            _runtime.log_training_phase(
                name, "StackingClassifier", "Model export", "Completed", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual stacking export completion before explainability scheduling.
        pass  # Verify removal of duplicate stacking classifier accuracy print
        progress_bar.update(1)  # Advance progress bar after stacking evaluation
        current_combination += 1  # Advance the global combination counter

        _runtime.write_memory_phase_event(
            "before_explainability_schedule", config=config, **phase_metadata, event_outcome="starting"
        )  # Publish stacking explainability scheduling start
        _runtime.log_training_phase(
            name, "StackingClassifier", "Explainability", "Started", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual stacking explainability dispatch as separate phase.
        explainability_outcome = "skipped"  # Track stacking explainability scheduling outcome
        if (
            config.get("explainability", {}).get("enabled", False) and experiment_mode == "original_only"
        ):  # Only queue explainability on original data
            try:  # Attempt to dispatch explainability for stacking model.
                explainability_dispatch = _runtime.schedule_explainability_job(
                    active_stacking_model,
                    "StackingClassifier",
                    X_test_subset,
                    y_test,
                    subset_feature_names,
                    file,
                    name,
                    execution_mode_str,
                    config,
                    experiment_mode,
                    hyperparameters_enabled,
                    training_ram_stats=stacking_ram_stats,
                )  # Dispatch explainability according to RAM-gated process policy.
                explainability_outcome = (
                    f"scheduled:{explainability_dispatch.get('mode', 'none')}"
                    if isinstance(explainability_dispatch, dict)
                    else "scheduled:none"
                )  # Track selected explainability execution mode.
            except Exception as e:  # If explainability queueing fails
                _exit_if_coordinator_memory_exhaustion()
                explainability_outcome = f"failed:{e}"  # Track stacking explainability scheduling failure
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}Explainability failed for StackingClassifier:"
                    f" {e}{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Log explainability failure before propagation.
                _runtime.log_training_phase(
                    name, "StackingClassifier", "Explainability", "Failed", hyperparameters_enabled, augmentation_ratio
                )  # Record contextual stacking explainability failure before preserving exception.
                raise  # Preserve explainability failure propagation.
        _runtime.log_training_phase(
            name,
            "StackingClassifier",
            "Explainability",
            explainability_outcome.capitalize(),
            hyperparameters_enabled,
            augmentation_ratio,
        )  # Report contextual truthful stacking explainability status.
        _runtime.write_memory_phase_event(
            "after_explainability_schedule", config=config, **phase_metadata, event_outcome=explainability_outcome
        )  # Publish stacking explainability scheduling completion
        _runtime.write_memory_phase_event(
            "before_memory_cleanup", config=config, **phase_metadata, event_outcome="starting"
        )  # Publish stacking cleanup start
        stacking_ram_stats = None
        active_stacking_model = artifact_context = (
            None  # Release fitted stacking, artifact metadata, and RAM statistics before returning.
        )
        _runtime.gc.collect()  # Reclaim any released stacking temporaries before returning
        _runtime.write_memory_phase_event(
            "after_memory_cleanup", config=config, **phase_metadata, event_outcome="completed"
        )  # Publish stacking cleanup completion

        return (stacking_result_entry, current_combination)  # Return result entry and updated combination counter
    except MemoryError as e:  # Handle stacking memory errors with diagnostic phase
        _exit_if_coordinator_memory_exhaustion()
        if "active_stacking_model" in locals():  # Release fitted stacking state after a memory failure.
            active_stacking_model = None  # Drop the fitted model reference before error reporting.
            _runtime.gc.collect()  # Reclaim released stacking state.
        if "stacking_ram_stats" in locals():  # Release stacking RAM statistics if allocated before memory failure.
            stacking_ram_stats = None  # Drop RAM statistics reference before error reporting.
        _runtime.write_memory_phase_event(
            "memory_error",
            config=config,
            classifier_name="StackingClassifier",
            feature_set_name=name,
            train_sample_count=len(y_train) if y_train is not None else None,
            test_sample_count=len(y_test) if y_test is not None else None,
            feature_count=X_train_n_cols,
            event_outcome=str(e),
        )  # Publish stacking memory error
        print(str(e))  # Print memory error to terminal logs
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send memory error via Telegram
        raise  # Preserve original MemoryError behavior
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        if "active_stacking_model" in locals():  # Release fitted stacking state after an evaluation failure.
            active_stacking_model = None  # Drop the fitted model reference before error reporting.
            _runtime.gc.collect()  # Reclaim released stacking state.
        if "stacking_ram_stats" in locals():  # Release stacking RAM statistics if allocated before failure.
            stacking_ram_stats = None  # Drop RAM statistics reference before error reporting.
        _runtime.write_memory_phase_event(
            "model_error",
            config=config,
            classifier_name="StackingClassifier",
            feature_set_name=name,
            train_sample_count=len(y_train) if y_train is not None else None,
            test_sample_count=len(y_test) if y_test is not None else None,
            feature_count=X_train_n_cols,
            event_outcome=str(e),
        )  # Publish stacking model error
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
    finally:
        experiment.close()
        if reservation is not None:
            reservation.close()


def evaluate_single_feature_set(
    idx,
    name,
    X_train_subset,
    X_test_subset,
    subset_feature_names_list,
    individual_models,
    stacking_model,
    y_train,
    y_test,
    file,
    execution_mode_str,
    attack_types_combined,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    hyperparams_map,
    scaler,
    label_encoder,
    transformer,
    input_feature_names,
    target_column,
    source_files,
    total_steps,
    current_combination,
    progress_bar,
    stacking_enabled=True,
    config=None,
    cache_dict=None,
    cache_ref_file=None,
    hyperparameters_enabled=False,
    train_row_metadata=None,
    test_row_metadata=None,
    preprocessing_time_s=None,
    pending_run_duration_tasks=None,
    *,
    _runtime,
):
    """
    Evaluate all individual classifiers and the stacking model on one non-empty feature subset.

    :param idx: 1-based index of the current feature set in the evaluation loop for logging.
    :param name: Name string identifying the current feature set used for output labeling.
    :param X_train_subset: Training feature matrix restricted to the current feature subset.
    :param X_test_subset: Test feature matrix restricted to the current feature subset.
    :param subset_feature_names_list: List of feature names for the current subset or None to derive from array.
    :param individual_models: Dictionary of model name to model instance pairs for individual evaluation.
    :param stacking_model: Stacking classifier instance built from the base models.
    :param y_train: Training target vector used for fitting all classifiers.
    :param y_test: Test target vector used for evaluating all classifiers.
    :param file: Dataset file path used for model artifact export and result labeling.
    :param execution_mode_str: Execution mode string ('separate_files' or 'combined_files') selecting the evaluation
        strategy.
    :param attack_types_combined: List of attack type strings for combined files evaluation mode or None for separate
        files evaluation mode.
    :param data_source_label: Data source label string included in result entries for traceability.
    :param experiment_id: Unique experiment identifier string included in result entries for traceability.
    :param experiment_mode: Experiment mode string included in result entries for traceability.
    :param augmentation_ratio: Augmentation ratio float included in result entries or None for original-only.
    :param hyperparams_map: Dictionary mapping model names to best hyperparameter dicts applied before training.
    :param scaler: Fitted StandardScaler instance used to transform subsets when needed.
    :param label_encoder: Label encoder fitted on original training labels.
    :param transformer: Optional PCA transformer fitted on original training features.
    :param input_feature_names: Ordered numeric schema before preprocessing.
    :param target_column: Positional target column name.
    :param source_files: Ordered original source files used for model identity.
    :param total_steps: Total number of evaluation steps across all feature sets used by the progress bar.
    :param current_combination: 1-based overall combination counter updated for each model evaluated.
    :param progress_bar: tqdm progress bar instance advanced after each model evaluation.
    :param config: Optional configuration dictionary; falls back to global CONFIG when None.
    :param cache_dict: Dictionary of previously cached results keyed by resume cache key for skip-if-cached logic.
    :param cache_ref_file: File path used when deriving the cache file location for atomic cache writes.
    :param preprocessing_time_s: Measured preprocessing seconds for this evaluation context.
    :param pending_run_duration_tasks: Mutable current-run pending task descriptors with resolved previous durations.
    :return: Tuple of (individual_results, stacking_result_entry, current_combination) containing per-model result dicts
        and updated combination counter.
    """

    print(
        f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Evaluating models on:"
        f" {_runtime.BackgroundColors.CYAN}{name} ({X_train_subset.shape[1]} features){_runtime.Style.RESET_ALL}"
    )  # Output evaluation status

    subset_feature_names = _runtime.setup_feature_set_names(
        name, X_train_subset, subset_feature_names_list
    )  # Determine feature names for this subset

    X_train_df, X_test_df = _runtime.convert_subset_to_dataframes(
        X_train_subset, X_test_subset, subset_feature_names
    )  # Convert feature arrays to dataframes with named columns

    individual_results, current_combination = _runtime.run_individual_classifiers_for_feature_set(
        name,
        individual_models,
        X_train_df,
        y_train,
        X_test_df,
        y_test,
        X_test_subset,
        X_train_subset.shape[1],
        file,
        execution_mode_str,
        attack_types_combined,
        data_source_label,
        experiment_id,
        experiment_mode,
        augmentation_ratio,
        hyperparams_map,
        scaler,
        label_encoder,
        transformer,
        input_feature_names,
        target_column,
        source_files,
        subset_feature_names,
        total_steps,
        current_combination,
        progress_bar,
        config=config,
        cache_dict=cache_dict,
        cache_ref_file=cache_ref_file,
        hyperparameters_enabled=hyperparameters_enabled,
        train_row_metadata=train_row_metadata,
        test_row_metadata=test_row_metadata,
        preprocessing_time_s=preprocessing_time_s,
        pending_run_duration_tasks=pending_run_duration_tasks,
    )  # Evaluate all individual classifiers and collect their result entries with resume support

    stacking_result_entry = None
    if stacking_enabled:  # Skip stacking entirely when disabled to save RAM/CPU
        stacking_result_entry, current_combination = _runtime.run_stacking_evaluation_for_feature_set(
            name,
            stacking_model,
            X_train_df,
            y_train,
            X_test_df,
            y_test,
            X_test_subset,
            X_train_subset.shape[1],
            file,
            execution_mode_str,
            attack_types_combined,
            data_source_label,
            experiment_id,
            experiment_mode,
            augmentation_ratio,
            scaler,
            label_encoder,
            transformer,
            input_feature_names,
            target_column,
            source_files,
            subset_feature_names,
            total_steps,
            current_combination,
            progress_bar,
            config=config,
            cache_dict=cache_dict,
            cache_ref_file=cache_ref_file,
            hyperparameters_enabled=hyperparameters_enabled,
            preprocessing_time_s=preprocessing_time_s,
            pending_run_duration_tasks=pending_run_duration_tasks,
            # Evaluate stacking classifier, export model artifacts, generate metric plots, and collect result entry with
            # resume support
        )

    return (
        individual_results,
        stacking_result_entry,
        current_combination,
    )  # Return per-model results and updated combination counter to the caller


def evaluate_feature_process_original_task(
    task,
    process_payload,
    resources,
    model_prototype,
    cache_dict,
    status_state,
    status_queue,
    *,
    _runtime,
):
    """
    Evaluate one original-data process task through the existing classifier path.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param resources: Worker-owned feature arrays and fitted preprocessing.
    :param model_prototype: Unfitted estimator prototype for this task.
    :param cache_dict: Worker-local resume cache mapping.
    :param status_state: Shared process-safe global and feature-local counters.
    :param status_queue: Multiprocessing lifecycle queue.
    :return: Persisted result entry, exact true labels, predictions, and class order.
    """

    active_model = _runtime.clone(
        model_prototype
    )  # Clone the process-local prototype so fitted state never crosses combinations
    model_X_train = resources["X_train"]  # Preserve row-wise 2D matrices for non-LSTM classifiers.
    model_y_train = resources["y_train"]  # Preserve row-aligned labels for non-LSTM classifiers.
    model_X_test = resources["X_test"]  # Preserve row-wise 2D test matrices for non-LSTM classifiers.
    model_y_test = resources["y_test"]  # Preserve row-aligned test labels for non-LSTM classifiers.
    sequence_metadata = None  # Store LSTM sequence-generation evidence only when used.
    if _runtime.is_lstm_classifier_name(
        task["classifier_name"]
    ):  # Convert only LSTM tasks after split, scaling, and feature materialization.
        with indexed_sequences():
            model_X_train, model_y_train, model_X_test, model_y_test, sequence_metadata = (
                _runtime.prepare_lstm_sequence_evaluation_inputs(
                    active_model,
                    resources["X_train"],
                    resources["y_train"],
                    resources["X_test"],
                    resources["y_test"],
                    resources.get("train_row_metadata"),
                    resources.get("test_row_metadata"),
                )
            )  # Build verified partition-local sequence tensors.
    artifact_feature_set = (  # Preserve the existing model slot identity
        f"{task['feature_set']} -"
        f" {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'}"
    )
    artifact_context = _runtime.build_feature_process_artifact_context(
        task, process_payload, active_model
    )  # Build unchanged original-model provenance
    dataset_name = (
        _runtime.build_filename_safe_dataset_identity(
            _runtime.resolve_canonical_dataset_identity(str(process_payload["file"]), True)
        )
        if process_payload["execution_mode"] == "combined_files"
        else _runtime.os.path.basename(_runtime.os.path.dirname(process_payload["file"]))
    )  # Resolve the established model artifact directory
    phase_metadata = {
        "dataset_identity": _runtime.os.path.basename(str(process_payload["file"])),
        "dataset_source": process_payload["file"],
        "experiment_run": task["experiment_run"],
        "execution_mode": process_payload["execution_mode"],
        "attack_scope": process_payload["attack_types_combined"],
        "data_source": task["data_source_label"],
        "experiment_mode": task["experiment_mode"],
        "augmentation_ratio": task["augmentation_ratio"],
        "feature_set_name": task["feature_set"],
        "hyperparameter_mode": (
            "Optimized Hyperparameters" if task["hyperparameters_enabled"] else "Default Hyperparameters"
        ),
        "classifier_name": task["classifier_name"],
        "train_sample_count": len(model_y_train),
        "test_sample_count": len(model_y_test),
        "feature_count": task["expected_n_features"],
        "n_jobs": _runtime.get_classifier_n_jobs(active_model),
        "combination_index": task["global_id"],
        "total_combinations": task["total_combinations"],
        "sequence_metadata": sequence_metadata,
    }  # Build compact existing watcher metadata without matrices
    training_ram_stats = EvaluationState()  # Hold only this classifier's bounded RAM statistics

    def active_workers_callback():
        return _runtime.format_active_workers_suffix(
            **_runtime.build_feature_process_active_worker_status(status_state, process_payload)
        )  # Read live active-worker count for local progress rows.

    def training_eta_callback(eta_label, eta_seconds):
        return _runtime.publish_feature_process_training_eta_event(
            task, process_payload, status_queue, eta_label, eta_seconds, status_state
        )  # Publish the first emitted factual progress ETA through the coordinator.

    def cancellation_checker():
        return _runtime.feature_process_runtime_skip_requested(
            task, process_payload
        )  # Check Telegram active-skip flag only at safe boundaries.

    _runtime.log_feature_process_combination(
        task, status_state, "Fit started"
    )  # Announce the blocking fit before existing heartbeat or unit progress begins
    estimated_training_seconds = _runtime.resolve_pending_task_duration(
        task
    ) or _runtime.estimate_feature_process_task_elapsed_seconds(
        task, cache_dict, process_payload
    )  # Use runtime-sort estimate or compute one from cache without reordering.
    metrics = _runtime.evaluate_individual_classifier(
        active_model,
        task["classifier_name"],
        model_X_train,
        model_y_train,
        model_X_test,
        model_y_test,
        process_payload["file"],
        resources["scaler"],
        task["expected_feature_names"],
        artifact_feature_set,
        config=process_payload["config"],
        phase_metadata=phase_metadata,
        training_ram_stats=training_ram_stats,
        fit_model=True,
        notification_context=_runtime.build_telegram_combination_header(
            task["feature_set"],
            task["classifier_name"],
            None,
            task["hyperparameters_enabled"],
            experiment_run=task["experiment_run"],
        ),
        hyperparameters_enabled=task["hyperparameters_enabled"],
        augmentation_ratio=task["augmentation_ratio"],
        training_eta_callback=training_eta_callback,
        estimated_training_seconds=estimated_training_seconds,
        cancellation_checker=cancellation_checker,
        local_combination_index=task.get("feature_local_position"),
        local_combination_total=task.get("feature_local_total"),
        active_workers_callback=active_workers_callback,
        previous_run_duration_label=task.get("previous_run_duration_label", "unavailable"),
        eta_pending_run_experiments_label=task.get("eta_pending_run_experiments_label", "unavailable"),
        class_labels=resources["label_encoder"].classes_,
    )  # Reuse evaluation with fitted encoder order.
    if cancellation_checker():
        raise _runtime.RuntimeSkipRequested(
            f"Runtime skip requested before persistence for active {task['classifier_name']}"
        )
    _runtime.log_feature_process_combination(
        task, status_state, "Prediction and metrics completed"
    )  # Announce completion of existing prediction and metric phases
    phase_runtime_fields = _runtime.build_runtime_phase_fields(
        process_payload["config"],
        task["feature_set"],
        task["classifier_name"],
        task["hyperparameters_enabled"],
        process_payload.get("preprocessing_time_s"),
        training_ram_stats,
    )  # Build phase runtime fields before immediate cache persistence.
    result_entry = _runtime.build_classifier_result_entry(
        active_model.__class__.__name__,
        process_payload["file"],
        process_payload["execution_mode"],
        process_payload["attack_types_combined"],
        task["feature_set"],
        "Individual",
        task["classifier_name"],
        task["data_source_label"],
        task["experiment_id"],
        task["experiment_mode"],
        None,
        task["expected_n_features"],
        len(model_y_train),
        len(model_y_test),
        metrics,
        task["expected_feature_names"],
        hyperparams_map=process_payload["optimized_params"] if task["hyperparameters_enabled"] else {},
        hyperparameters_enabled=task["hyperparameters_enabled"],
        effective_hyperparameters=_runtime.serialize_effective_estimator_parameters(active_model),
        experiment_run=task["experiment_run"],
        phase_runtime_fields=phase_runtime_fields,
    )  # Build the run-scoped cache and export result payload
    _runtime.log_feature_process_combination(
        task, status_state, "Persistence started"
    )  # Announce the atomic result transaction
    _runtime.persist_cache_result_entry(
        process_payload["cache_ref_file"], result_entry, cache_dict, config=process_payload["config"]
    )  # Persist and verify this completed result immediately through the process-safe cache transaction
    training_ram_stats.publish()
    retention_matrix_prefix = None
    if not _runtime.completed_classifier_requires_retention(
        process_payload["config"],
        task["experiment_mode"],
        requires_model_artifact=task.get("requires_model_artifact", False),
    ):
        retention_matrix_prefix = _runtime.persist_per_run_confusion_matrix_artifacts_safely(
            result_entry,
            model_y_test,
            metrics[7],
            resources["label_encoder"].classes_,
            process_payload["cache_ref_file"],
            process_payload["config"],
        )
        task["_retention_matrix_persisted"] = bool(retention_matrix_prefix)
    if _runtime.should_export_completed_classifier(
        process_payload["config"],
        result_entry,
        retention_matrix_prefix,
        requires_model_artifact=task.get("requires_model_artifact", False),
    ):
        exported_model_path = _runtime.export_model_and_scaler(
            active_model,
            resources["scaler"],
            dataset_name,
            task["classifier_name"],
            feature_set=artifact_feature_set,
            dataset_csv_path=process_payload["file"],
            config=process_payload["config"],
            artifact_context=artifact_context,
            label_encoder=resources["label_encoder"],
            transformer=resources["transformer"],
        )  # Persist the fitted model and preprocessing through the existing process-safe model transaction
        _runtime.persist_exported_model_filename(
            process_payload["cache_ref_file"],
            result_entry,
            cache_dict,
            exported_model_path,
            config=process_payload["config"],
        )  # Atomically replace the exact persisted worker row with the successful export basename.
    _runtime.log_feature_process_combination(
        task, status_state, "Persistence completed"
    )  # Confirm result and model durability before completion counting
    exact_predictions = metrics[
        7
    ]  # Retain exact predictions only until coordinator resolves existing new-best semantics.
    label_classes = resources[
        "label_encoder"
    ].classes_  # Retain fitted encoder order for scientifically interpretable artifacts.
    del (
        active_model,
        artifact_context,
        training_ram_stats,
        phase_metadata,
    )  # Release fitted model and combination-specific metadata while retaining artifact evidence.
    _runtime.gc.collect()  # Reclaim estimator, predictions, probabilities, and metric temporaries before the next task
    return (
        result_entry,
        model_y_test,
        exact_predictions,
        label_classes,
    )  # Return local evidence without copying it through multiprocessing transport.


def evaluate_feature_process_augmented_task(
    task,
    process_payload,
    ratio_data,
    model_prototype,
    cache_dict,
    status_state,
    *,
    _runtime,
):
    """
    Evaluate one augmented-testing process task through the existing loaded-model path.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param ratio_data: Current ratio-specific sampled feature and label views.
    :param model_prototype: Unfitted estimator prototype used for artifact identity.
    :param cache_dict: Worker-local resume cache mapping.
    :param status_state: Shared process-safe global and feature-local counters.
    :return: Persisted result entry, exact true labels, predictions, and class order.
    """

    artifact_feature_set = (  # Preserve the existing original-model slot identity
        f"{task['feature_set']} -"
        f" {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'}"
    )
    artifact_context = _runtime.build_feature_process_artifact_context(
        task, process_payload, model_prototype
    )  # Build unchanged original-model provenance
    dataset_name = (
        _runtime.build_filename_safe_dataset_identity(
            _runtime.resolve_canonical_dataset_identity(str(process_payload["file"]), True)
        )
        if process_payload["execution_mode"] == "combined_files"
        else _runtime.os.path.basename(_runtime.os.path.dirname(process_payload["file"]))
    )  # Resolve the established model artifact directory
    artifact_bundle, rejection_reason = _runtime.load_existing_model_if_available(
        task["classifier_name"],
        process_payload["file"],
        dataset_name,
        artifact_feature_set,
        artifact_context,
        config=process_payload["config"],
    )  # Load only a complete compatible original-trained model bundle
    if (
        artifact_bundle is None
    ):  # Recover an artifact that became incompatible after the preflight, including a concurrent replacement.
        _runtime.log_feature_process_combination(
            task,
            status_state,
            f"Original model load rejected ({rejection_reason}); retrying verified original-data retraining",
        )  # Explain the recovery without recording a second original experiment.
        _runtime.ensure_feature_process_original_model_artifact(
            task, process_payload, model_prototype, status_state, None
        )  # Serialize model reconstruction and preserve the existing original metrics cache.
        artifact_bundle, rejection_reason = _runtime.load_existing_model_if_available(
            task["classifier_name"],
            process_payload["file"],
            dataset_name,
            artifact_feature_set,
            artifact_context,
            config=process_payload["config"],
        )  # Load the replacement model through the strict production validation path.
        if artifact_bundle is None:  # Fail only after a genuine reconstruction attempt and validation.
            raise RuntimeError(
                f"Original-trained artifact unavailable after retraining for {task['feature_set']} -"
                f" {task['classifier_name']}: {rejection_reason}"
            )  # Surface the exact remaining incompatibility.
    loaded_model = artifact_bundle["model"]  # Resolve the persisted original-trained classifier
    y_augmented = (
        _runtime.np.asarray(ratio_data["y_encoded"], dtype=_runtime.np.int64)
        if "y_encoded" in ratio_data
        else _runtime.np.asarray(
            artifact_bundle["label_encoder"].transform(ratio_data["y_raw"]), dtype=_runtime.np.int64
        )
    )  # Reuse shared exact encoding or apply the persisted original-training label encoder
    prediction_rows = max(
        1,
        int(
            process_payload["config"]
            .get("stacking", {})
            .get("memory_management", {})
            .get("process_memmap_chunk_rows", 100000)
        ),
    )  # Reuse the established bounded row setting for augmented transformation and prediction
    lstm_mode = _runtime.is_lstm_classifier_name(
        task["classifier_name"]
    )  # Select the verified sequence-based augmented inference path.
    y_predicted = (
        None if lstm_mode else _runtime.np.empty(len(y_augmented), dtype=_runtime.np.int64)
    )  # Do not allocate row-level predictions for sequence classifiers.
    model_feature_indices = (
        None
        if task["feature_set"] in {"Full Features", "PCA Components"}
        else [
            artifact_bundle["input_feature_names"].index(feature) for feature in artifact_bundle["model_feature_names"]
        ]
    )  # Resolve selected columns once outside the bounded loop
    _runtime.log_feature_process_combination(
        task, status_state, f"Bounded transformation and prediction started (Batch Rows={prediction_rows})"
    )  # Announce the memory-bounded inference phase
    preprocessing_seconds = 0.0  # Track bounded augmented scaling and feature transformation time.
    prediction_seconds = 0.0  # Track bounded augmented model prediction time.
    if lstm_mode:  # Predict only source-local 3D sequences and align metrics to their final labels.
        y_augmented, y_predicted, preprocessing_seconds, prediction_seconds = (
            _runtime.predict_feature_process_augmented_lstm(
                task, process_payload, ratio_data, artifact_bundle, y_augmented, prediction_rows, model_feature_indices
            )
        )  # Preserve batch overlap and trained sequence policy.
    for start in range(
        0, 0 if lstm_mode else len(y_augmented), prediction_rows
    ):  # Keep existing unchanged row-batch evaluation for non-LSTM classifiers.
        if _runtime.feature_process_runtime_skip_requested(task, process_payload):
            raise _runtime.RuntimeSkipRequested(
                f"Runtime skip requested during augmented prediction for active {task['classifier_name']}"
            )
        end = min(start + prediction_rows, len(y_augmented))  # Resolve the current bounded batch end
        preprocessing_started_at = (
            _runtime.time.perf_counter()
        )  # Start bounded augmented preprocessing timer for this batch.
        scaled_batch = _runtime.np.asarray(
            artifact_bundle["scaler"].transform(ratio_data["X_raw"][start:end])
        )  # Scale only the current raw memmap slice
        if artifact_bundle["transformer"] is not None:  # Apply the persisted PCA transformer to the current batch
            model_batch = _runtime.np.asarray(
                artifact_bundle["transformer"].transform(scaled_batch)
            )  # Preserve exact PCA inference semantics without a complete dense matrix
        elif model_feature_indices is None:  # Reuse the complete scaled batch for Full Features
            model_batch = scaled_batch  # Avoid an identical all-column batch copy
        else:  # Select the persisted feature order within the current batch
            model_batch = scaled_batch[
                :, model_feature_indices
            ]  # Materialize only selected columns for the current bounded batch
        preprocessing_seconds += (
            _runtime.time.perf_counter() - preprocessing_started_at
        )  # Accumulate bounded augmented preprocessing time.
        prediction_started_at = _runtime.time.perf_counter()  # Start bounded augmented prediction timer for this batch.
        if type(loaded_model) is _runtime.GradientBoostingClassifier:

            def check_gb_batch_cancelled():
                if _runtime.feature_process_runtime_skip_requested(task, process_payload):
                    raise _runtime.RuntimeSkipRequested(
                        f"Runtime skip requested during augmented prediction for active {task['classifier_name']}"
                    )

            batch_predictions = _runtime.predict_gradient_bounded(
                loaded_model,
                model_batch,
                _runtime.gradient_prediction_rows(process_payload["config"]),
                cancellation_check=check_gb_batch_cancelled,
            )
        else:
            batch_predictions = loaded_model.predict(model_batch)
        assert y_predicted is not None
        y_predicted[start:end] = _runtime.np.asarray(
            batch_predictions, dtype=_runtime.np.int64
        )  # Preserve compact row-aligned output.
        del batch_predictions
        prediction_seconds += (
            _runtime.time.perf_counter() - prediction_started_at
        )  # Accumulate bounded augmented prediction time.
        del scaled_batch, model_batch  # Release current batch matrices before the next transformation
    if _runtime.feature_process_runtime_skip_requested(task, process_payload):
        raise _runtime.RuntimeSkipRequested(
            f"Runtime skip requested before augmented persistence for active {task['classifier_name']}"
        )
    _runtime.log_feature_process_combination(
        task, status_state, "Bounded transformation and prediction completed"
    )  # Confirm complete bounded inference before metrics
    training_ram_stats = EvaluationState()
    _runtime.log_feature_process_combination(
        task, status_state, "Metrics started"
    )  # Announce persisted-model metrics after bounded prediction

    def cancellation_checker():
        return _runtime.feature_process_runtime_skip_requested(
            task, process_payload
        )  # Check Telegram active-skip flag before metrics and persistence.

    metrics = _runtime.evaluate_individual_classifier(
        loaded_model,
        task["classifier_name"],
        None,
        None,
        None,
        y_augmented,
        process_payload["file"],
        artifact_bundle["scaler"],
        task["expected_feature_names"],
        artifact_feature_set,
        config=process_payload["config"],
        training_ram_stats=training_ram_stats,
        fit_model=False,
        notification_context=_runtime.build_telegram_combination_header(
            task["feature_set"],
            task["classifier_name"],
            task["augmentation_ratio"],
            task["hyperparameters_enabled"],
            experiment_run=task["experiment_run"],
        ),
        hyperparameters_enabled=task["hyperparameters_enabled"],
        augmentation_ratio=task["augmentation_ratio"],
        precomputed_predictions=y_predicted,
        precomputed_prediction_seconds=prediction_seconds,
        cancellation_checker=cancellation_checker,
        local_combination_index=task.get("feature_local_position"),
        local_combination_total=task.get("feature_local_total"),
        class_labels=artifact_bundle["label_encoder"].classes_,
    )  # Reuse predictions and fitted encoder order without reconstructing a complete transformed matrix.
    if cancellation_checker():
        raise _runtime.RuntimeSkipRequested(
            f"Runtime skip requested before augmented persistence for active {task['classifier_name']}"
        )
    _runtime.log_feature_process_combination(
        task, status_state, "Prediction and metrics completed"
    )  # Confirm existing loaded-model phases completed
    phase_runtime_fields = _runtime.build_runtime_phase_fields(
        process_payload["config"],
        task["feature_set"],
        task["classifier_name"],
        task["hyperparameters_enabled"],
        preprocessing_seconds,
        training_ram_stats,
    )  # Build phase runtime fields before immediate cache persistence.
    result_entry = _runtime.build_classifier_result_entry(
        loaded_model.__class__.__name__,
        process_payload["file"],
        process_payload["execution_mode"],
        process_payload["attack_types_combined"],
        task["feature_set"],
        "Individual",
        task["classifier_name"],
        task["data_source_label"],
        task["experiment_id"],
        task["experiment_mode"],
        task["augmentation_ratio"],
        task["expected_n_features"],
        task["expected_n_samples_train"],
        len(y_augmented),
        metrics,
        task["expected_feature_names"],
        hyperparams_map=process_payload["optimized_params"] if task["hyperparameters_enabled"] else {},
        hyperparameters_enabled=task["hyperparameters_enabled"],
        effective_hyperparameters=_runtime.serialize_effective_estimator_parameters(loaded_model),
        experiment_run=task["experiment_run"],
        phase_runtime_fields=phase_runtime_fields,
    )  # Build the run-scoped augmented-testing result payload
    result_entry["exported_model_filename"] = artifact_bundle[
        "exported_model_filename"
    ]  # Reference the exact validated original-trained artifact used by this new augmented evaluation.
    _runtime.log_feature_process_combination(
        task, status_state, "Persistence started"
    )  # Announce the atomic augmented result transaction
    _runtime.persist_cache_result_entry(
        process_payload["cache_ref_file"], result_entry, cache_dict, config=process_payload["config"]
    )  # Persist and verify this completed result immediately
    training_ram_stats.publish()
    _runtime.log_feature_process_combination(
        task, status_state, "Persistence completed"
    )  # Confirm augmented result durability
    label_classes = artifact_bundle[
        "label_encoder"
    ].classes_  # Retain fitted encoder order for scientifically interpretable artifacts.
    del (
        loaded_model,
        artifact_bundle,
        artifact_context,
        metrics,
        training_ram_stats,
    )  # Release model and metadata while retaining exact artifact evidence.
    _runtime.gc.collect()  # Reclaim all combination-specific augmented evaluation memory
    return (
        result_entry,
        y_augmented,
        y_predicted,
        label_classes,
    )  # Return local evidence without copying it through multiprocessing transport.


def evaluate_feature_process_augmented_training_task(
    task,
    process_payload,
    resources,
    ratio_data,
    model_prototype,
    cache_dict,
    status_state,
    status_queue,
    *,
    _runtime,
):
    """Fit one ratio-specific classifier on augmented training rows and fixed original test rows.

    :param task: Active train-augmentation task descriptor.
    :param process_payload: Shared worker configuration and provenance.
    :param resources: Original split feature and preprocessing resources.
    :param ratio_data: Current synthetic ratio source data.
    :param model_prototype: Unfitted process-local classifier prototype.
    :param cache_dict: Worker-local cache mapping for atomic persistence.
    :param status_state: Shared worker lifecycle state.
    :param status_queue: Coordinator notification queue.
    :return: Persisted result, original test labels, predictions, and label classes.
    """

    training_data = _runtime.build_feature_process_augmented_training_data(
        task, process_payload, resources, ratio_data
    )  # Build bounded combined training arrays without altering original test resources.
    active_model = None  # Reserve the ratio-specific estimator reference for unconditional cleanup.
    try:  # Release ratio-specific model and memmaps on every outcome.
        active_model = _runtime.clone(model_prototype)  # Isolate fitted state to this ratio-specific model.
        model_X_train = training_data["X_train"]  # Use original plus selected synthetic training features.
        model_y_train = training_data["y_train"]  # Use aligned original plus selected synthetic labels.
        model_X_test = resources["X_test"]  # Preserve unchanged original held-out test features.
        model_y_test = resources["y_test"]  # Preserve unchanged original held-out test labels.
        raw_training_rows = len(
            model_y_train
        )  # Preserve row-level training cardinality before optional sequence windowing.
        raw_test_rows = len(model_y_test)  # Preserve row-level held-out cardinality before optional sequence windowing.
        if _runtime.is_lstm_classifier_name(
            task["classifier_name"]
        ):  # Build source-local windows independently inside each partition.
            with indexed_sequences():
                model_X_train, model_y_train, model_X_test, model_y_test, _ = (
                    _runtime.prepare_lstm_sequence_evaluation_inputs(
                        active_model,
                        training_data["X_train"],
                        training_data["y_train"],
                        resources["X_test"],
                        resources["y_test"],
                        training_data["train_metadata"],
                        resources.get("test_row_metadata"),
                    )
                )  # Prevent synthetic and original sequences crossing source boundaries.
        artifact_feature_set = (  # Isolate ratio-trained artifact paths.
            f"{task['feature_set']} -"
            f" {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'} -"
            f" TrainAugmented@{int(float(task['augmentation_ratio']) * 100)}%"
        )
        artifact_context = _runtime.build_feature_process_artifact_context(
            task,
            dict(process_payload, synthetic_source_snapshot=ratio_data.get("synthetic_source_snapshot")),
            active_model,
        )  # Identify materialized candidate rows even if the input files were subsequently replaced.
        if "synthetic_selection_sha256" in training_data:
            artifact_context["synthetic_selection_sha256"] = training_data["synthetic_selection_sha256"]
            artifact_context["synthetic_rows"] = training_data["synthetic_rows"]
        dataset_name = (
            _runtime.build_filename_safe_dataset_identity(
                _runtime.resolve_canonical_dataset_identity(str(process_payload["file"]), True)
            )
            if process_payload["execution_mode"] == "combined_files"
            else _runtime.os.path.basename(_runtime.os.path.dirname(process_payload["file"]))
        )  # Resolve existing dataset artifact directory.
        training_ram_stats = EvaluationState()  # Retain bounded training resource measurements.

        def cancellation_checker():
            return _runtime.feature_process_runtime_skip_requested(
                task, process_payload
            )  # Honor cancellation at existing safe boundaries.

        def eta_callback(eta_label, eta_seconds):
            return _runtime.publish_feature_process_training_eta_event(
                task, process_payload, status_queue, eta_label, eta_seconds, status_state
            )  # Preserve worker ETA notifications.

        _runtime.log_feature_process_combination(
            task,
            status_state,
            f"Train augmentation selected {training_data['synthetic_rows']} synthetic rows; fit started",
        )  # Report actual synthetic training cardinality.
        metrics = _runtime.evaluate_individual_classifier(
            active_model,
            task["classifier_name"],
            model_X_train,
            model_y_train,
            model_X_test,
            model_y_test,
            process_payload["file"],
            resources["scaler"],
            task["expected_feature_names"],
            artifact_feature_set,
            config=process_payload["config"],
            training_ram_stats=training_ram_stats,
            fit_model=True,
            notification_context=_runtime.build_telegram_combination_header(
                task["feature_set"],
                task["classifier_name"],
                task["augmentation_ratio"],
                task["hyperparameters_enabled"],
                experiment_run=task["experiment_run"],
            ),
            hyperparameters_enabled=task["hyperparameters_enabled"],
            augmentation_ratio=task["augmentation_ratio"],
            training_eta_callback=eta_callback,
            estimated_training_seconds=_runtime.resolve_pending_task_duration(task),
            cancellation_checker=cancellation_checker,
            local_combination_index=task.get("feature_local_position"),
            local_combination_total=task.get("feature_local_total"),
            active_workers_callback=lambda: _runtime.format_active_workers_suffix(
                **_runtime.build_feature_process_active_worker_status(status_state, process_payload)
            ),
            class_labels=resources["label_encoder"].classes_,
        )  # Fit fresh ratio model and evaluate only fixed original test data.
        if cancellation_checker():  # Avoid result publication after accepted active cancellation.
            raise _runtime.RuntimeSkipRequested(
                f"Runtime skip requested before augmented-training persistence for {task['classifier_name']}"
            )  # Preserve existing cancellation semantics.
        phase_runtime_fields = _runtime.build_runtime_phase_fields(
            process_payload["config"],
            task["feature_set"],
            task["classifier_name"],
            task["hyperparameters_enabled"],
            process_payload.get("preprocessing_time_s"),
            training_ram_stats,
        )  # Preserve phase timing persistence.
        result_entry = _runtime.build_classifier_result_entry(
            active_model.__class__.__name__,
            process_payload["file"],
            process_payload["execution_mode"],
            process_payload["attack_types_combined"],
            task["feature_set"],
            "Individual",
            task["classifier_name"],
            task["data_source_label"],
            task["experiment_id"],
            task["experiment_mode"],
            task["augmentation_ratio"],
            task["expected_n_features"],
            raw_training_rows,
            raw_test_rows,
            metrics,
            task["expected_feature_names"],
            hyperparams_map=process_payload["optimized_params"] if task["hyperparameters_enabled"] else {},
            hyperparameters_enabled=task["hyperparameters_enabled"],
            effective_hyperparameters=_runtime.serialize_effective_estimator_parameters(active_model),
            experiment_run=task["experiment_run"],
            phase_runtime_fields=phase_runtime_fields,
        )  # Persist actual original-plus-synthetic rows and fixed original held-out rows.
        _runtime.persist_cache_result_entry(
            process_payload["cache_ref_file"], result_entry, cache_dict, config=process_payload["config"]
        )  # Persist ratio-specific metric result atomically.
        training_ram_stats.publish()
        from utils.synthetic_dashboard import publish_utility

        publish_utility(_runtime, process_payload, task, ratio_data, training_data, result_entry)
        retention_matrix_prefix = None
        if not _runtime.completed_classifier_requires_retention(
            process_payload["config"],
            task["experiment_mode"],
            requires_model_artifact=task.get("requires_model_artifact", False),
        ):
            retention_matrix_prefix = _runtime.persist_per_run_confusion_matrix_artifacts_safely(
                result_entry,
                model_y_test,
                metrics[7],
                resources["label_encoder"].classes_,
                process_payload["cache_ref_file"],
                process_payload["config"],
            )
            task["_retention_matrix_persisted"] = bool(retention_matrix_prefix)
        if _runtime.should_export_completed_classifier(
            process_payload["config"],
            result_entry,
            retention_matrix_prefix,
            requires_model_artifact=task.get("requires_model_artifact", False),
        ):
            exported_path = _runtime.export_model_and_scaler(
                active_model,
                resources["scaler"],
                dataset_name,
                task["classifier_name"],
                feature_set=artifact_feature_set,
                dataset_csv_path=process_payload["file"],
                config=process_payload["config"],
                artifact_context=artifact_context,
                label_encoder=resources["label_encoder"],
                transformer=resources["transformer"],
            )  # Persist fresh compatible ratio-trained artifact atomically.
            _runtime.persist_exported_model_filename(
                process_payload["cache_ref_file"],
                result_entry,
                cache_dict,
                exported_path,
                config=process_payload["config"],
            )  # Persist exported artifact reference atomically.
        return (
            result_entry,
            model_y_test,
            metrics[7],
            resources["label_encoder"].classes_,
        )  # Return original test evidence for coordinator artifact reporting.
    finally:  # Release ratio-specific resources after result persistence or failure.
        if active_model is not None:  # Release the fitted estimator when clone construction completed.
            if _runtime.is_disk_forest(active_model):
                active_model.estimators_.close()
            del active_model  # Release ratio-specific fitted model.
        _runtime.cleanup_feature_process_augmented_training_data(
            training_data
        )  # Release worker-owned combined training memmaps.
        _runtime.gc.collect()  # Reclaim model and metric temporaries before next worker task.
