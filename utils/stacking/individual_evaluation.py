"""Individual evaluation implementation for stacking.

The structural runtime interface lists only the collaborators used by this
domain. The entry point remains their owner; lookups stay live so callbacks,
mutable process state, and tests retain their existing semantics.
"""

from utils.stacking.classifier_result_reporting import report_evaluation
from collections.abc import Callable
from typing import Any, Protocol


def _shared_input(model, train, test, config) -> bool:
    """Confirm a single dense buffer with no query conversion or later explanation snapshot."""
    from utils.stacking.run_artifacts import in_run_lane

    if not in_run_lane() or config.get("explainability", {}).get("enabled", False):
        return False
    import numpy as np
    from sklearn.neighbors import KNeighborsClassifier

    if type(model) is not KNeighborsClassifier or getattr(model, "_fit_method", None) != "brute":
        return False
    fitted = getattr(model, "_fit_X", None)
    return (
        fitted is not None
        and all(isinstance(x, np.ndarray) and x.ndim == 2 and x.flags.c_contiguous for x in (train, fitted, test))
        and train.shape == fitted.shape
        and train.shape[1] == test.shape[1]
        and train.dtype == fitted.dtype == test.dtype == np.float64
        and fitted.ctypes.data == train.ctypes.data
    )


class IndividualEvaluationRuntime(Protocol):
    """Structural contract for live domain collaborators."""

    ACTIVE_METRIC_COMPARISON_BASELINES: Any
    BackgroundColors: Any
    CONFIG: Any
    GradientBoostingClassifier: Any
    RandomForestClassifier: Any
    RuntimeSkipRequested: Any
    Style: Any
    TELEGRAM_BOT: Any
    TRAINING_RAM_SAMPLE_INTERVAL_SECONDS: Any
    calculate_execution_time: Callable[..., Any]
    classifier_feature_count: Callable[..., Any]
    compute_classification_metrics: Callable[..., Any]
    fit_classifier_with_progress: Callable[..., Any]
    format_metric_comparison_suffix: Callable[..., Any]
    gc: Any
    get_classifier_n_jobs: Callable[..., Any]
    get_classifier_params_digest: Callable[..., Any]
    gradient_prediction_rows: Any
    log_training_phase: Callable[..., Any]
    np: Any
    os: Any
    predict_gradient_bounded: Any
    predict_knn: Any
    predict_random_forest: Any
    send_telegram_message: Any
    start_training_ram_monitor: Callable[..., Any]
    stop_training_ram_monitor: Callable[..., Any]
    store_training_ram_stats: Callable[..., Any]
    sys: Any
    time: Any
    verbose_output: Callable[..., Any]
    write_memory_phase_event: Callable[..., Any]


def evaluate_individual_classifier(
    _owned_model,
    model_name,
    X_train,
    y_train,
    X_test,
    y_test,
    dataset_file,
    scaler,
    feature_names,
    feature_set,
    config,
    phase_metadata,
    training_ram_stats,
    fit_model,
    notification_context,
    hyperparameters_enabled,
    augmentation_ratio,
    precomputed_predictions,
    precomputed_prediction_seconds,
    training_eta_callback,
    estimated_training_seconds,
    cancellation_checker,
    local_combination_index,
    local_combination_total,
    active_workers_callback,
    previous_run_duration_label,
    eta_pending_run_experiments_label,
    class_labels,
    *,
    _runtime: IndividualEvaluationRuntime,
):
    """
    Trains an individual classifier and evaluates its performance on the test set.

    :param model: The classifier model object to train.
    :param model_name: Name of the classifier (for logging).
    :param X_train: Training features (scaled numpy array).
    :param y_train: Training target labels (encoded Series/array).
    :param X_test: Testing features (scaled numpy array).
    :param y_test: Testing target labels (encoded Series/array).
    :param dataset_file: Path to dataset file
    :param scaler: Scaler object
    :param feature_names: List of feature names
    :param feature_set: Feature set name
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param phase_metadata: Optional compact watcher metadata for this classifier
    :param training_ram_stats: Mutable holder receiving classifier training RAM statistics
    :param fit_model: Whether to fit on original training data before prediction
    :param notification_context: Exact evaluation combination label for remote notifications
    :param hyperparameters_enabled: Whether optimized hyperparameters are active, or None outside an evaluation
        combination.
    :param augmentation_ratio: Authoritative augmentation ratio, or None for original data.
    :param precomputed_predictions: Optional predictions produced through bounded augmented-data batches.
    :param precomputed_prediction_seconds: Time already spent producing bounded predictions.
    :param training_eta_callback: Optional callback receiving the first emitted nonfinal training ETA.
    :param estimated_training_seconds: Optional historical total training duration for heartbeat-only ETA.
    :param cancellation_checker: Optional callable returning True when this active evaluation should abort before
        persistence.
    :param previous_run_duration_label: Persisted earlier run duration label.
    :param eta_pending_run_experiments_label: Historical duration sum for pending run experiments.
    :param class_labels: Original labels in fitted LabelEncoder order, or None when unavailable.
    :return: Metrics tuple preserving (accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, elapsed
        time, predictions) before appended macro and per-class F1 values.
    """
    model = _owned_model.pop()

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG
        phase_metadata = dict(phase_metadata or {})  # Normalize watcher metadata for safe reuse
        training_ram_monitor = None  # Initialize classifier RAM monitor state for exception-safe cleanup.

        try:  # Attempt to obtain only the model's own parameters for logging
            params_raw = (
                model.get_params(deep=False) if hasattr(model, "get_params") else {}
            )  # Get top-level estimator params only
        except Exception:  # On any error retrieving params
            params_raw = {}  # Fallback to empty dict when parameters cannot be read

        try:  # Build a compact, truncated string representation of parameters for safe logging
            filtered_params = {}  # Prepare a filtered dict that replaces nested estimators with class names
            for k, v in (params_raw.items() if isinstance(params_raw, dict) else []):  # Iterate over top-level params
                if hasattr(v, "fit") or hasattr(
                    v, "predict"
                ):  # Detect estimator-like objects and replace with class name
                    try:
                        filtered_params[k] = (
                            v.__class__.__name__
                        )  # Use class name for estimator objects for readability
                    except Exception:
                        filtered_params[k] = str(type(v))  # Fallback to type string when class name retrieval fails
                else:
                    filtered_params[k] = v  # Preserve simple values as-is

            # filtered_params = list(filtered_params.items())[:6]  # Limit to first N items to avoid excessive output
            params_snapshot = ", ".join(
                f"{k}={v}" for k, v in filtered_params.items()
            )  # Join key=value pairs for display
            # if len(params_snapshot) > 240:  # Truncate overly long snapshots for readability
            #     params_snapshot = params_snapshot[:237] + "..."  # Truncate and append ellipsis
        except Exception:  # On failure during snapshot formatting
            params_snapshot = ""  # Use empty string when formatting fails

        _runtime.verbose_output(  # Output the verbose message including a compact classifier parameter snapshot
            f"{_runtime.BackgroundColors.GREEN}{'Training' if fit_model else 'Evaluating loaded'}"
            f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.BackgroundColors.GREEN}"
            # Message with compact params snapshot
            f" Params:{_runtime.BackgroundColors.CYAN}{params_snapshot}{_runtime.Style.RESET_ALL}",
            config=config,  # Configuration used for verbose output routing
        )

        start_time = _runtime.time.time()  # Record the start time
        training_time_seconds = 0.0  # Track fit-only runtime for phase-separated results.
        inference_time_seconds = float(
            precomputed_prediction_seconds
        )  # Track prediction-only runtime, including bounded augmented batches.

        if fit_model:  # Fit only during the original-data training lifecycle.
            _runtime.log_training_phase(
                feature_set, model_name, "Training", "Started", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual training separately from later combination phases.
            _runtime.sys.stdout.flush()  # Flush stdout before model training to ensure logs are visible under nohup
            training_ram_monitor = _runtime.start_training_ram_monitor(
                _runtime.TRAINING_RAM_SAMPLE_INTERVAL_SECONDS
            )  # Start RAM monitoring immediately before classifier fit.
            training_started_at = _runtime.time.perf_counter()  # Start fit-only phase timer.
            try:  # Ensure RAM monitoring stops even when classifier fit fails.
                _runtime.fit_classifier_with_progress(
                    model,
                    X_train,
                    y_train,
                    feature_set,
                    model_name,
                    config=config,
                    hyperparameters_enabled=hyperparameters_enabled,
                    augmentation_ratio=augmentation_ratio,
                    eta_callback=training_eta_callback,
                    estimated_total_seconds=estimated_training_seconds,
                    cancellation_checker=cancellation_checker,
                    local_combination_index=local_combination_index,
                    local_combination_total=local_combination_total,
                    active_workers_callback=active_workers_callback,
                    previous_run_duration_label=previous_run_duration_label,
                    eta_pending_run_experiments_label=eta_pending_run_experiments_label,
                    forest_dataset_file=dataset_file,
                )  # Fit once with contextual public callbacks or heartbeat reporting.
            finally:  # Stop RAM monitoring immediately after classifier fit exits.
                training_time_seconds = _runtime.time.perf_counter() - training_started_at  # Stop fit-only phase timer.
                classifier_ram_stats = _runtime.stop_training_ram_monitor(
                    training_ram_monitor
                )  # Summarize RAM usage across this classifier fit.
                _runtime.store_training_ram_stats(
                    training_ram_stats, classifier_ram_stats
                )  # Associate RAM statistics with this classifier only.
                training_ram_monitor = None  # Clear monitor state after stop processing.
            if classifier_ram_stats.get("thread_alive", False):  # Verify whether sampler thread cleanup completed.
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] RAM monitor thread remained alive after training"
                    f" {model_name}.{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Log monitor cleanup anomaly without changing classifier results.
            _runtime.log_training_phase(
                feature_set, model_name, "Training", "Completed", hyperparameters_enabled, augmentation_ratio
            )  # Mark contextual fit completion without implying combination completion.
            params_digest = _runtime.get_classifier_params_digest(model)  # Build fitted classifier parameter digest
            fit_metadata = dict(phase_metadata)  # Copy caller watcher metadata
            fit_metadata.update(
                {
                    "dataset_identity": (
                        _runtime.os.path.basename(str(dataset_file))
                        if dataset_file is not None
                        else fit_metadata.get("dataset_identity")
                    ),
                    "classifier_name": model_name,
                    "classifier_params_digest": params_digest,
                    "classifier_params_reference": f"sha256:{params_digest.get('digest')}",
                    "train_sample_count": len(y_train),
                    "test_sample_count": len(y_test),
                    "feature_count": _runtime.classifier_feature_count(X_train, fit_metadata.get("feature_count")),
                    "n_jobs": _runtime.get_classifier_n_jobs(model),
                    "event_outcome": "fit_completed",
                }
            )  # Build fit completion watcher metadata
            _runtime.write_memory_phase_event(
                "after_classifier_fit", config=config, **fit_metadata
            )  # Publish classifier fit completion
        else:
            _runtime.store_training_ram_stats(
                training_ram_stats, _runtime.stop_training_ram_monitor(None)
            )  # Preserve RAM-stat shape without starting a training monitor.
            _runtime.log_training_phase(
                feature_set,
                model_name,
                "Training",
                "Skipped (persisted model)",
                hyperparameters_enabled,
                augmentation_ratio,
            )  # Record contextual loaded-model evaluation without fit.

        if callable(cancellation_checker) and cancellation_checker():
            raise _runtime.RuntimeSkipRequested(f"Runtime skip requested before prediction for active {model_name}")
        _runtime.log_training_phase(
            feature_set, model_name, "Prediction", "Started", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual prediction as distinct from model training.
        if fit_model:
            from utils.stacking.run_scheduler import report_phase

            report_phase("prediction_shared_input" if _shared_input(model, X_train, X_test, config) else "prediction")
        prediction_started_at = _runtime.time.perf_counter()  # Start prediction-only phase timer.

        def check_rf_prediction_cancelled():
            if callable(cancellation_checker) and cancellation_checker():
                raise _runtime.RuntimeSkipRequested(f"Runtime skip requested during prediction for active {model_name}")

        y_pred = (
            _runtime.np.asarray(precomputed_predictions)
            if precomputed_predictions is not None
            else (
                _runtime.predict_gradient_bounded(
                    model,
                    X_test,
                    _runtime.gradient_prediction_rows(config),
                    cancellation_check=check_rf_prediction_cancelled,
                )
                if type(model) is _runtime.GradientBoostingClassifier
                else (
                    _runtime.predict_random_forest(
                        model, X_test, config, cancellation_check=check_rf_prediction_cancelled
                    )
                    if type(model) is _runtime.RandomForestClassifier
                    else _runtime.predict_knn(model, X_test, config)
                )
            )
        )  # Preserve original dispatch and precomputed results.
        if precomputed_predictions is None:  # Use local timer only when prediction was executed here.
            inference_time_seconds = (
                _runtime.time.perf_counter() - prediction_started_at
            )  # Stop local prediction-only phase timer.
        _runtime.log_training_phase(
            feature_set, model_name, "Prediction", "Completed", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual prediction completion before metric computation.
        if callable(cancellation_checker) and cancellation_checker():
            raise _runtime.RuntimeSkipRequested(f"Runtime skip requested after prediction for active {model_name}")

        elapsed_time = (
            _runtime.time.time() - start_time + float(precomputed_prediction_seconds)
        )  # Include bounded prediction time already completed by the augmented caller
        if training_ram_stats is not None:  # Persist phase timers through the existing per-classifier metadata holder.
            training_ram_stats["training_time_s"] = training_time_seconds  # Store fit-only runtime for result rows.
            training_ram_stats["inference_time_s"] = (
                inference_time_seconds  # Store prediction-only runtime for result rows.
            )

        _runtime.log_training_phase(
            feature_set, model_name, "Metrics", "Started", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual metric computation as separate phase.
        if fit_model:
            report_phase("metrics")
        acc, prec, rec, f1, fpr, fnr, macro_f1, per_class_f1 = _runtime.compute_classification_metrics(
            y_test, y_pred, class_labels=class_labels
        )  # Compute canonical metrics once from the existing prediction vector.
        _runtime.log_training_phase(
            feature_set, model_name, "Metrics", "Completed", hyperparameters_enabled, augmentation_ratio
        )  # Mark contextual metrics completion before reporting and persistence.
        if callable(cancellation_checker) and cancellation_checker():
            raise _runtime.RuntimeSkipRequested(f"Runtime skip requested after metrics for active {model_name}")

        human_time = _runtime.calculate_execution_time(
            elapsed_time
        )  # Convert elapsed duration to human-readable string using helper
        total_seconds = int(round(elapsed_time))  # Reuse elapsed_time as total seconds for reporting
        train_seconds = total_seconds if fit_model else 0  # Report zero training time for persisted-model evaluation.
        exec_seconds = total_seconds  # Reuse total seconds as execution time when only one timer exists
        evaluation_mode = None  # Initialize evaluation mode string from config or global CONFIG
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG as fallback
        mode_raw = config.get("execution", {}).get("execution_mode")  # Obtain execution mode from config if present
        if mode_raw:  # If an execution mode string exists in config
            evaluation_mode = mode_raw.replace("_", " ").title().replace(" ", "")  # Normalize to CamelCase style
        if evaluation_mode is None:  # If still not resolved
            evaluation_mode = "SeparateFiles"  # Default to SeparateFiles when unknown
        msg = (  # Report explicit averaging semantics.
            f"{_runtime.BackgroundColors.CYAN}{model_name}{_runtime.BackgroundColors.GREEN}: Mode"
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
        msg = f"{msg}{
                _runtime.format_metric_comparison_suffix(f1, elapsed_time, _runtime.ACTIVE_METRIC_COMPARISON_BASELINES)
            }"  # Show like-for-like historical comparisons when cached baselines exist.
        notification_origin = (
            "[COMPUTED] Model fitted and evaluated in this run"
            if fit_model
            else "[LOADED MODEL] Persisted model evaluated without fitting in this run"
        )  # Distinguish fitting from persisted-model evaluation
        notification_label = (
            notification_context or feature_set or model_name
        )  # Preserve the most specific available evaluation identity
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
    except _runtime.RuntimeSkipRequested:
        try:
            model = None
            _runtime.gc.collect()
        except Exception:
            pass
        raise
    except MemoryError as e:  # Handle classifier memory errors with a diagnostic phase
        error_metadata = dict(phase_metadata or {})  # Copy watcher metadata for memory error
        error_metadata.update(
            {
                "dataset_identity": (
                    _runtime.os.path.basename(str(dataset_file))
                    if dataset_file is not None
                    else error_metadata.get("dataset_identity")
                ),
                "classifier_name": model_name,
                "train_sample_count": len(y_train) if y_train is not None else error_metadata.get("train_sample_count"),
                "test_sample_count": len(y_test) if y_test is not None else error_metadata.get("test_sample_count"),
                "feature_count": _runtime.classifier_feature_count(X_train, error_metadata.get("feature_count")),
                "n_jobs": _runtime.get_classifier_n_jobs(model),
                "event_outcome": str(e),
            }
        )  # Build memory error watcher metadata
        _runtime.write_memory_phase_event(
            "memory_error", config=config, **error_metadata
        )  # Publish classifier memory error
        try:
            model = None  # Release the partially fitted estimator before heavy error reporting
            _runtime.gc.collect()  # Reclaim estimator-owned memory best-effort
        except Exception:
            pass  # Do not mask the original MemoryError
        print(str(e))  # Print memory error to terminal logs
        raise  # Preserve original MemoryError behavior
    except Exception as e:
        error_metadata = dict(phase_metadata or {})  # Copy watcher metadata for model error
        error_metadata.update(
            {
                "dataset_identity": (
                    _runtime.os.path.basename(str(dataset_file))
                    if dataset_file is not None
                    else error_metadata.get("dataset_identity")
                ),
                "classifier_name": model_name,
                "train_sample_count": len(y_train) if y_train is not None else error_metadata.get("train_sample_count"),
                "test_sample_count": len(y_test) if y_test is not None else error_metadata.get("test_sample_count"),
                "feature_count": _runtime.classifier_feature_count(X_train, error_metadata.get("feature_count")),
                "n_jobs": _runtime.get_classifier_n_jobs(model),
                "event_outcome": str(e),
            }
        )  # Build model error watcher metadata
        _runtime.write_memory_phase_event(
            "model_error", config=config, **error_metadata
        )  # Publish classifier model error
        try:
            model = None  # Release the partially fitted estimator before heavy error reporting
            _runtime.gc.collect()  # Reclaim estimator-owned memory best-effort
        except Exception:
            pass  # Do not mask the original exception
        print(str(e))
        raise
