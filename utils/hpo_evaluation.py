"""HPO metric computation and legacy combination evaluation.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""

from typing import Any


def compute_confusion_rates(cm, *, _runtime):
    """
    Compute average FPR, FNR, TPR, TNR from a confusion matrix.

    :param cm: confusion matrix (numpy array)
    :return: tuple(mean_fpr, mean_fnr, mean_tpr, mean_tnr)
    """

    try:
        n_classes = cm.shape[0]  # Number Of classes from confusion matrix shape
        fpr_list, fnr_list, tpr_list, tnr_list = [], [], [], []  # Initialize lists to collect rates

        for i in range(n_classes):  # Iterate each class index
            tp = cm[i, i]  # True positives for class i
            fn = cm[i, :].sum() - tp  # False negatives for class i
            fp = cm[:, i].sum() - tp  # False positives for class i
            tn = cm.sum() - tp - fn - fp  # True negatives for class i

            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # False positive rate computation
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # False negative rate computation
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # True positive rate (recall) computation
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # True negative rate computation

            fpr_list.append(fpr)  # Collect FPR
            fnr_list.append(fnr)  # Collect FNR
            tpr_list.append(tpr)  # Collect TPR
            tnr_list.append(tnr)  # Collect TNR

        return (
            float(_runtime.np.mean(fpr_list)),
            float(_runtime.np.mean(fnr_list)),
            float(_runtime.np.mean(tpr_list)),
            float(_runtime.np.mean(tnr_list)),
        )  # Return mean rates as floats
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def compute_metrics_from_predictions(model, y_true, y_pred, X, *, performance_config, _runtime):
    """
    Compute a standard metrics dict from true/predicted labels and model.

    :param model: trained estimator (may provide predict_proba)
    :param y_true: true labels (array-like)
    :param y_pred: predicted labels (array-like)
    :param X: feature matrix (optional, used for predict_proba)
    :return: dict with metrics
    """

    try:
        metrics = {}  # Container for computed metrics

        f1 = _runtime.f1_score(
            y_true, y_pred, average="weighted", zero_division=_runtime.cast(_runtime.Any, 0)
        )  # Weighted F1 score with zero_division guard for single-class folds
        accuracy = _runtime.accuracy_score(y_true, y_pred)  # Accuracy score
        precision = _runtime.precision_score(
            y_true, y_pred, average="weighted", zero_division=_runtime.cast(_runtime.Any, 0)
        )  # Precision with zero_division guard
        recall = _runtime.recall_score(
            y_true, y_pred, average="weighted", zero_division=_runtime.cast(_runtime.Any, 0)
        )  # Recall with zero_division guard
        mcc = _runtime.matthews_corrcoef(y_true, y_pred)  # Matthews correlation coefficient
        try:  # Attempt Cohen's kappa safely to handle single-class fold edge cases
            kappa = _runtime.cohen_kappa_score(y_true, y_pred)  # Cohen's kappa
        except Exception:  # If kappa computation fails on single-class fold, fall back to zero
            kappa = 0.0  # Default kappa to zero when computation is undefined

        metrics.update(
            {
                "f1_score": float(f1),  # Store F1 as float
                "accuracy": float(accuracy),  # Store accuracy
                "precision": float(precision),  # Store precision
                "recall": float(recall),  # Store recall
                "matthews_corrcoef": float(mcc),  # Store MCC
                "cohen_kappa": float(kappa),  # Store Cohen's kappa
            }
        )

        try:  # Compute confusion matrix-based metrics
            cm = _runtime.confusion_matrix(y_true, y_pred)  # Compute confusion matrix
            fpr, fnr, tpr, tnr = _runtime.compute_confusion_rates(cm)  # Compute averaged rates
            metrics["false_positive_rate"] = fpr  # Add FPR to metrics
            metrics["false_negative_rate"] = fnr  # Add FNR
            metrics["true_positive_rate"] = tpr  # Add TPR
            metrics["true_negative_rate"] = tnr  # Add TNR
        except Exception:  # If confusion matrix computation fails
            pass  # Ignore if confusion-based metrics fail

        try:  # Attempt to compute ROC-AUC if possible
            if X is not None and hasattr(model, "predict_proba"):  # Verifies if model supports predict_proba
                y_pred_proba = _runtime.predict_estimator(
                    model,
                    X,
                    (
                        performance_config
                        if performance_config is not None
                        else _runtime.hpo_owner_config(_runtime.HPO_RUNTIME_CONFIG, exclusive=True)
                    ),
                    "predict_proba",
                )  # Preserve native probability semantics.
                roc_auc = _runtime.roc_auc_score(
                    y_true, y_pred_proba, multi_class="ovr", average="weighted"
                )  # Compute ROC-AUC
                metrics["roc_auc_score"] = float(roc_auc)  # Store ROC-AUC
        except Exception:  # If ROC-AUC computation fails
            pass  # Ignore ROC-AUC computation errors

        return metrics  # Return assembled metrics dict
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def evaluate_single_combination(
    model, model_name, keys, combination, X_train, y_train, current_index, total_combinations, *, _runtime
):
    """
    Function to evaluate a single parameter combination.
    Designed to be called in parallel via ThreadPoolExecutor with memory safety.

    :param model: Clone of the model instance
    :param model_name: Name of the model being tested
    :param keys: Parameter names
    :param combination: Parameter values for this combination
    :param X_train: Training features
    :param y_train: Training labels
    :param current_index: Current combination index (1-based)
    :param total_combinations: Total number of combinations to test
    :return: Tuple (current_params, metrics_dict, elapsed)
    """

    try:
        current_params = dict(zip(keys, combination))  # Build dict of current params

        if (
            hasattr(model, "__class__") and model.__class__.__name__ == "LogisticRegression"
        ):  # Special handling for Logistic Regression
            penalty = current_params.get("penalty")  # Get penalty parameter
            if (
                penalty != "elasticnet" and "l1_ratio" in current_params
            ):  # If penalty is not elasticnet, remove l1_ratio
                current_params = {
                    k: v for k, v in current_params.items() if k != "l1_ratio"
                }  # Remove l1_ratio if not needed

        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT,
            [f"Testing {model_name} combination {current_index}/{total_combinations}: {current_params}"],
        )

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}[DEBUG] Evaluating combination"
            f" {_runtime.BackgroundColors.CYAN}{current_index}/{total_combinations}{_runtime.BackgroundColors.GREEN}"
            f" for {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.BackgroundColors.GREEN}:"
            f" {_runtime.BackgroundColors.CYAN}{current_params}{_runtime.Style.RESET_ALL}"
        )  # Log the current parameters being evaluated so each combination is individually identifiable

        svm_linear_substitution = (  # Determine once per combination whether LinearSVC substitution applies
            _runtime.USE_LINEAR_SVC_FOR_LINEAR_KERNEL and current_params.get("kernel") == "linear"
        )  # True when substitution is enabled and the current combination uses a linear kernel

        if svm_linear_substitution:  # Verify if LinearSVC substitution is active for this combination
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] LinearSVC substitution active: replacing SVC(kernel='linear',"
                f" C={current_params.get('C', 1.0)}) with LinearSVC for faster equivalent linear"
                f" training.{_runtime.Style.RESET_ALL}"
            )  # Log LinearSVC substitution activation so the operator knows the estimator swap is in effect

        start_time = _runtime.time.time()  # Start timing
        metrics = None  # Initialize metrics as None
        try:
            y_train_arr = _runtime.np.asarray(
                y_train
            )  # Convert y_train to numpy array to prevent pandas label-indexing KeyError on non-sequential Series index
            cv = _runtime.StratifiedKFold(
                n_splits=10, shuffle=True, random_state=42
            )  # Initialize stratified 10-fold cross-validator for robust evaluation
            total_folds = cv.get_n_splits()  # Determine total number of folds for per-fold reporting
            fold_metrics_list = []  # Accumulate per-fold metric dicts for aggregation
            fold_elapsed = []  # Accumulate per-fold elapsed times for diagnostics

            for fold_idx, (train_idx, val_idx) in enumerate(
                cv.split(X_train, y_train_arr), start=1
            ):  # Generate stratified fold indices with index for reporting
                X_tr, X_val = (
                    X_train[train_idx],
                    X_train[val_idx],
                )  # Slice training and validation features using positional indices
                y_tr, y_val = (
                    y_train_arr[train_idx],
                    y_train_arr[val_idx],
                )  # Slice training and validation labels using safe positional numpy indexing

                if svm_linear_substitution:  # Verify if LinearSVC should replace SVC for this fold
                    linear_c = float(
                        current_params.get("C", 1.0)
                    )  # Extract C regularization parameter for LinearSVC construction
                    linear_max_iter = (
                        _runtime.SVM_MAX_ITER
                        if _runtime.SVM_MAX_ITER >= 0
                        else 10000
                        # Translate SVC's unlimited sentinel (-1) to a large finite limit because LinearSVC requires
                        # max_iter >= 0
                    )
                    clf = _runtime.LinearSVC(
                        C=linear_c, max_iter=linear_max_iter, random_state=42
                    )  # LinearSVC does not accept -1; use translated finite limit
                    _runtime.verbose_output(
                        f"{_runtime.BackgroundColors.GREEN}[DEBUG] LinearSVC fold instance:"
                        f" C={_runtime.BackgroundColors.CYAN}{linear_c}{_runtime.BackgroundColors.GREEN},"
                        f" max_iter={_runtime.BackgroundColors.CYAN}{linear_max_iter}{_runtime.Style.RESET_ALL}"
                    )  # Log the fresh LinearSVC instance parameters for this fold
                else:  # Use the standard clone-and-set-params path for all other models and kernels
                    clf = _runtime.clone(
                        model
                        # Create a fresh model instance for this fold to prevent state leakage across folds
                        # and combinations
                    )
                    clf.set_params(
                        **current_params
                    )  # Apply the exact current hyperparameter combination to the fresh clone

                t0 = _runtime.time.time()  # Record fold fit start time for timing breakdown
                _runtime.fit_estimator(
                    clf, X_tr, y_tr, _runtime.hpo_owner_config(_runtime.HPO_RUNTIME_CONFIG, exclusive=True)
                )  # Preserve fold fit semantics.
                elapsed_fit = _runtime.time.time() - t0  # Measure fold fit elapsed time for the timing breakdown

                t1 = _runtime.time.time()  # Record fold predict start time for timing breakdown
                y_pred = _runtime.predict_estimator(
                    clf, X_val, _runtime.hpo_owner_config(_runtime.HPO_RUNTIME_CONFIG, exclusive=True)
                )  # Shared exact inference.
                elapsed_predict = (
                    _runtime.time.time() - t1
                )  # Measure fold predict elapsed time for the timing breakdown

                elapsed_fold = (
                    elapsed_fit + elapsed_predict
                )  # Compute total fold elapsed as the sum of fit and predict time

                m = _runtime.compute_metrics_from_predictions(
                    clf, y_val, y_pred, X_val
                )  # Compute evaluation metrics for this fold

                if m is not None:  # Verify if metrics were successfully computed for this fold
                    fold_metrics_list.append(m)  # Accumulate valid fold metrics for aggregation
                    fold_elapsed.append(elapsed_fold)  # Accumulate fold elapsed time alongside its metrics

                try:  # Try to extract per-fold f1 score for reporting
                    fold_f1 = (
                        m.get("f1_score") if (m is not None and isinstance(m, dict)) else None
                    )  # Extract f1_score when available in metrics dict
                except Exception:  # On any extraction error
                    fold_f1 = None  # Fallback to None when extraction fails

                f1_display = (
                    f"{fold_f1:.6f}"
                    if (fold_f1 is not None and isinstance(fold_f1, (int, float)))
                    else (str(fold_f1) if fold_f1 is not None else "N/A")
                )  # Format f1 with 6 decimals when numeric, otherwise N/A

                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.GREEN}[DEBUG]"
                    f" {_runtime.BackgroundColors.CYAN}{current_index}/{total_combinations} Combination: Fold"
                    f" [{fold_idx}/{total_folds}] — F1:"
                    f" {_runtime.BackgroundColors.CYAN}{f1_display}{_runtime.BackgroundColors.GREEN} Fit:"
                    f" {_runtime.BackgroundColors.CYAN}{elapsed_fit:.3f}s{_runtime.BackgroundColors.GREEN} | Predict:"
                    f" {_runtime.BackgroundColors.CYAN}{elapsed_predict:.3f}s{_runtime.BackgroundColors.GREEN} | Total:"
                    f" {_runtime.BackgroundColors.CYAN}{elapsed_fold:.3f}s{_runtime.Style.RESET_ALL}"
                )  # Log per-fold timing and f1 with fold index for diagnosis of slow combinations

            if len(fold_metrics_list) == 0:  # Verify if all folds failed to produce valid metrics
                metrics = _runtime.ObservedMetrics(
                    {"f1_score": 0.0}, "no_valid_folds", 0, total_folds
                )  # Preserve fallback score
            else:
                aggregated: dict[Any, Any] = {}  # Initialize aggregated metrics dictionary across all valid folds
                keys_all = set().union(
                    *(d.keys() for d in fold_metrics_list)
                )  # Collect the union of all metric keys present across folds

                for k in keys_all:  # Iterate over each metric key to aggregate across folds
                    vals = [
                        d.get(k) for d in fold_metrics_list if d.get(k) is not None
                    ]  # Collect non-None values for this metric across folds

                    if len(vals) == 0:  # Verify if no folds produced a value for this metric
                        aggregated[k] = None  # Assign None when no valid values are present
                    else:
                        try:  # Attempt numeric mean aggregation for the metric
                            aggregated[k] = float(
                                _runtime.np.mean(vals)
                            )  # Compute the mean of all valid fold values as the aggregated metric
                        except Exception:  # Fall back to first value when mean computation fails
                            aggregated[k] = vals[0]  # Use first available fold value as fallback aggregate

                metrics = _runtime.evaluated_metrics(aggregated, len(fold_metrics_list), total_folds)
                if "f1_score" in metrics:  # Verify if f1_score is present in the aggregated metrics
                    metrics["f1_score"] = (
                        metrics.get("f1_score", 0.0) if metrics.get("f1_score") is not None else 0.0
                    )  # Ensure f1_score is always a float value and never None

        except MemoryError:
            print(
                f"{_runtime.BackgroundColors.RED}MemoryError with params {current_params}. Consider reducing dataset"
                f" size or n_jobs.{_runtime.Style.RESET_ALL}"
            )  # Log MemoryError with reduction hint
            metrics = _runtime.ObservedMetrics({"f1_score": 0.0}, "memory_failure")
        except KeyboardInterrupt:
            raise  # Propagate keyboard interrupt without suppression
        except Exception as e:
            print(
                f"{_runtime.BackgroundColors.RED}[ERROR] evaluate_single_combination: evaluation failure for"
                f" {model_name} params {current_params}: {type(e).__name__}: {e}{_runtime.Style.RESET_ALL}"
            )  # Log the real exception unconditionally regardless of VERBOSE so failures are always visible in logs
            # Print full traceback to stdout so the exact failing line is recorded in the log file
            _runtime.traceback.print_exc()
            metrics = _runtime.ObservedMetrics({"f1_score": 0.0}, "evaluation_failure")

        elapsed = _runtime.time.time() - start_time

        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT,
            [
                f"Completed {model_name} combination {current_index}/{total_combinations} with F1:"
                f" {metrics.get('f1_score') if metrics is not None and metrics.get('f1_score') is not None else 'N/A'}"
                f" in {_runtime.calculate_execution_time(start_time, _runtime.time.time())}"
            ],
        )  # Log completion reporting N/A only when F1 is genuinely unavailable

        return current_params, metrics, elapsed
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def update_best_if_improved(
    metrics, elapsed, current_params, best_score, best_params, best_elapsed, all_results, *, _runtime
):
    """
    Update and return the best score, params, and elapsed time when the current combination improves on the best seen so
    far.

    :param metrics: Optional dict of metric names to values; when None or missing "f1_score" the best is left unchanged.
    :param elapsed: Execution time in seconds for the current combination.
    :param current_params: Dictionary of hyperparameter names to values for the current combination.
    :param best_score: Current best F1 score across all combinations evaluated so far.
    :param best_params: Current best hyperparameter dictionary corresponding to best_score.
    :param best_elapsed: Execution time of the current best combination.
    :param all_results: Accumulated list of result entries used to look up the best combination's execution time.
    :return: Tuple of (best_score, best_params, best_elapsed) updated when the current combination is better.
    """

    if metrics is None or "f1_score" not in metrics:  # Skip update when metrics are unavailable or incomplete
        return best_score, best_params, best_elapsed  # Return unchanged best values when no valid F1 score exists
    f1 = metrics["f1_score"]  # Extract F1 score from the evaluated metrics
    current_best_elapsed = (
        next((r["execution_time"] for r in all_results if r.get("f1_score") == best_score), float("inf"))
        if best_score != -float("inf")
        else float("inf")
    )  # Look up execution time of the current best combination for tie-breaking by speed
    if (f1 > best_score) or (
        f1 == best_score and elapsed < current_best_elapsed
    ):  # Accept when F1 improves or ties with lower elapsed
        best_score = f1  # Update the best F1 score
        best_params = current_params  # Record the params that achieved the best score
        best_elapsed = elapsed  # Record the execution time of the new best combination
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}New best F1 score:"
            f" {_runtime.BackgroundColors.CYAN}{best_score}{_runtime.BackgroundColors.GREEN} with params:"
            f" {_runtime.BackgroundColors.CYAN}{best_params}{_runtime.Style.RESET_ALL}"
        )  # Log the new best for observability
    return best_score, best_params, best_elapsed  # Return the possibly updated best values to the caller


def build_result_entry_with_metrics(current_params, elapsed, metrics, *, _runtime):
    """
    Build an OrderedDict result entry from a hyperparameter combination, execution time, and evaluation metrics.

    :param current_params: Dictionary of hyperparameter names to values for this combination.
    :param elapsed: Execution time in seconds for this combination, rounded to the nearest integer.
    :param metrics: Optional dict of metric names to values; when None only params and time are included.
    :return: OrderedDict with "params" (JSON string), "execution_time", and any available metric fields.
    """

    result_entry = _runtime.OrderedDict(
        [("params", _runtime.json.dumps(current_params)), ("execution_time", int(round(float(elapsed))))]
    )  # Build base result entry with serialized params and rounded execution time
    if metrics is not None:  # Append formatted metric values when evaluation succeeded
        formatted_metrics = dict(metrics)  # Preserve full-precision metric values without truncation
        result_entry.update(formatted_metrics)  # Merge full-precision metrics into the result entry
    return result_entry  # Return the fully built result entry to the caller


def evaluate_combination_and_handle_failure(
    model, model_name, keys, combo, X_train, y_train, local_counter, total_combinations, *, _runtime
):
    """
    Evaluate a single hyperparameter combination and return a safe result tuple even when evaluation fails.

    :param model: Cloned model instance to evaluate with the given hyperparameter combination.
    :param model_name: Name of the model used in warning messages on failure.
    :param keys: List of hyperparameter names corresponding to values in combo.
    :param combo: Tuple of hyperparameter values to apply to the model for this evaluation.
    :param X_train: Training feature matrix.
    :param y_train: Training target vector.
    :param local_counter: 1-based local index of this combination within the current model's grid.
    :param total_combinations: Total number of combinations for the current model for progress display.
    :return: Tuple of (current_params, metrics, elapsed) where metrics is None and elapsed is 0.0 on failure.
    """

    try:  # Attempt to evaluate this hyperparameter combination on the cloned model
        current_params, metrics, elapsed = _runtime.evaluate_single_combination(
            _runtime.clone(model), model_name, keys, combo, X_train, y_train, local_counter, total_combinations
        )  # Run evaluation and return params, metrics, elapsed
    except Exception as worker_err:  # Recover from per-combination failures without aborting the outer loop
        current_params = dict(zip(keys, combo))  # Reconstruct the param dict from keys and combo for the result entry
        metrics = None  # Mark metrics as unavailable when evaluation failed
        elapsed = 0.0  # Report zero elapsed time for failed evaluations
        print(
            f"{_runtime.BackgroundColors.YELLOW}Warning: Combination {current_params} failed:"
            f" {worker_err}{_runtime.Style.RESET_ALL}"
        )  # Warn about the failed combination
    return current_params, metrics, elapsed  # Return the safe result tuple to the caller
