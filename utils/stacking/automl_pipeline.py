"""Automl pipeline implementation for stacking.

The structural runtime interface lists only the collaborators used by this
domain. The entry point remains their owner; lookups stay live so callbacks,
mutable process state, and tests retain their existing semantics.
"""

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from utils.stacking.fold_preprocessing import fold_estimator, search_input
from utils.stacking import automl_protocol as protocol
from typing import Any, Protocol


class AutomlPipelineRuntime(Protocol):
    """Structural contract for live domain collaborators."""

    Any: Any
    BackgroundColors: Any
    CONFIG: Any
    Path: Any
    StackingClassifier: Any
    StratifiedKFold: Any
    Style: Any
    TELEGRAM_BOT: Any
    add_hardware_column: Callable[..., Any]
    automl_cross_validate_model: Callable[..., Any]
    automl_objective: Callable[..., Any]
    automl_stacking_objective: Callable[..., Any]
    build_automl_results_list: Callable[..., Any]
    build_automl_stacking_model: Callable[..., Any]
    build_training_progress: Callable[..., Any]
    calculate_execution_time: Callable[..., Any]
    cast: Any
    classifier_catalog: Any
    compute_classification_metrics: Callable[..., Any]
    create_model_from_params: Callable[..., Any]
    dump: Any
    evaluate_automl_model_on_test: Callable[..., Any]
    export_automl_best_config: Callable[..., Any]
    export_automl_best_model: Callable[..., Any]
    export_automl_pipeline_artifacts: Callable[..., Any]
    export_automl_search_history: Callable[..., Any]
    extract_top_automl_models: Callable[..., Any]
    f1_score: Any
    fit_classifier_with_progress: Callable[..., Any]
    generate_csv_and_image: Callable[..., Any]
    get_automl_search_spaces: Callable[..., Any]
    get_stacking_output_dir: Callable[..., Any]
    json: Any
    log_training_phase: Callable[..., Any]
    normalize_metadata_for_json: Callable[..., Any]
    np: Any
    optuna: Any
    os: Any
    pd: Any
    is_lstm_metadata_column: Callable[..., bool]
    prepare_automl_training_data: Callable[..., Any]
    print_automl_pipeline_header: Callable[..., Any]
    re: Any
    resolve_canonical_dataset_identity: Callable[..., Any]
    resolve_dataset_root_path: Callable[..., Any]
    resolve_path_represents_directory: Callable[..., Any]
    resolve_persisted_augmentation_ratio: Callable[..., Any]
    roc_auc_score: Any
    run_automl_model_search: Callable[..., Any]
    run_automl_model_search_and_eval: Callable[..., Any]
    run_automl_stacking_phase: Callable[..., Any]
    run_automl_stacking_search: Callable[..., Any]
    save_automl_results: Callable[..., Any]
    scale_and_split: Callable[..., Any]
    send_exception_via_telegram: Any
    send_telegram_message: Any
    suggest_hyperparameters_for_model: Callable[..., Any]
    sys: Any
    time: Any
    validate_output_path: Callable[..., Any]
    verbose_output: Callable[..., Any]


def suggest_hyperparameters_for_model(
    trial,
    model_name,
    search_spaces,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Suggests hyperparameters for a given model using an Optuna trial.

    :param trial: Optuna trial object for parameter suggestion
    :param model_name: Name of the model to suggest hyperparameters for
    :param search_spaces: Dictionary of search space definitions
    :return: Dictionary of suggested hyperparameters
    """

    try:
        space = search_spaces.get(model_name, {})  # Get the search space for this model
        params = {}  # Initialize empty parameters dictionary

        for param_name, config in space.items():  # Iterate over each parameter definition
            param_type = config[0]  # Extract the parameter type

            if param_type == "int":  # Integer parameter
                params[param_name] = trial.suggest_int(param_name, config[1], config[2])  # Suggest integer value
            elif param_type == "float":  # Float parameter (uniform)
                params[param_name] = trial.suggest_float(param_name, config[1], config[2])  # Suggest float value
            elif param_type == "float_log":  # Float parameter (log scale)
                params[param_name] = trial.suggest_float(
                    param_name, config[1], config[2], log=True
                )  # Suggest log-scaled float
            elif param_type == "categorical":  # Categorical parameter
                params[param_name] = trial.suggest_categorical(param_name, config[1])  # Suggest from categories
            elif param_type == "int_or_none":  # Integer or None parameter
                use_none = trial.suggest_categorical(f"{param_name}_none", [True, False])  # Decide whether to use None
                if use_none:  # If None is selected
                    params[param_name] = None  # Set parameter to None
                else:  # Otherwise suggest an integer
                    params[param_name] = trial.suggest_int(param_name, config[1], config[2])  # Suggest integer value

        return params  # Return the suggested parameters
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def create_model_from_params(
    model_name,
    params,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Creates a classifier instance from a model name and hyperparameters dictionary.

    :param model_name: Name of the classifier to instantiate
    :param params: Dictionary of hyperparameters to apply
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Instantiated classifier object
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        automl_random_state = config.get("automl", {}).get("random_state", 42)  # Get random state from config
        n_jobs = config.get("evaluation", {}).get("n_jobs", 1)  # Get n_jobs from config

        clean_params = {k: v for k, v in params.items() if not k.endswith("_none")}  # Copy params excluding _none flags

        return _runtime.classifier_catalog.create_automl(
            model_name,
            clean_params,
            config,
            automl_random_state,
            n_jobs,
        )
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def automl_cross_validate_model(
    model,
    X_train,
    y_train,
    cv_folds,
    trial,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Performs stratified cross-validation on a model and returns mean F1 score.

    :param model: Classifier instance to evaluate
    :param X_train: Training features array
    :param y_train: Training target array (numpy)
    :param cv_folds: Number of cross-validation folds
    :param trial: Optional Optuna trial for intermediate reporting and pruning
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Mean cross-validated F1 score
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        automl_random_state = config.get("automl", {}).get("random_state", 42)  # Get random state from config

        from sklearn.base import clone

        X_train = search_input(X_train)
        skf = _runtime.StratifiedKFold(
            n_splits=cv_folds, shuffle=True, random_state=automl_random_state
        )  # Create stratified k-fold
        f1_scores = []  # Initialize list for F1 scores

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):  # Iterate over folds
            protocol.check_fold(train_idx, val_idx, len(y_train), automl_random_state, cv_folds, fold_idx)
            X_fold_train = X_train[train_idx]  # Get fold training features
            y_fold_train = y_train[train_idx]  # Get fold training target
            X_fold_val = X_train[val_idx]  # Get fold validation features
            y_fold_val = y_train[val_idx]  # Get fold validation target

            # The ensemble already owns one scaler per inner base-estimator fit.
            candidate = clone(model)
            if not isinstance(candidate, _runtime.StackingClassifier):
                candidate = fold_estimator(candidate)
            candidate.fit(X_fold_train, y_fold_train)
            if isinstance(candidate, _runtime.StackingClassifier):
                protocol.record_oof(candidate.cv, y_fold_train, train_idx, key=(cv_folds, fold_idx))
            y_pred = candidate.predict(X_fold_val)  # Predict on fold validation data
            fold_f1 = _runtime.f1_score(
                y_fold_val, y_pred, average="weighted", zero_division=_runtime.cast(_runtime.Any, 0)
            )  # Calculate fold F1
            f1_scores.append(fold_f1)  # Append fold F1 score

            if trial is not None:  # If Optuna trial is provided
                trial.report(_runtime.np.mean(f1_scores), fold_idx)  # Report intermediate value for pruning
                if trial.should_prune():  # Verify if trial should be pruned
                    raise _runtime.optuna.exceptions.TrialPruned()  # Prune this trial

        return float(_runtime.np.mean(f1_scores))  # Return mean F1 score across folds as Python float
    except _runtime.optuna.exceptions.TrialPruned:
        raise
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def automl_objective(
    trial,
    X_train,
    y_train,
    cv_folds,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Optuna objective function for automated model and hyperparameter selection.

    :param trial: Optuna trial object
    :param X_train: Training features array
    :param y_train: Training target array (numpy)
    :param cv_folds: Number of cross-validation folds
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Mean cross-validated F1 score (to maximize)
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        search_spaces = _runtime.get_automl_search_spaces(
            config=config
        )  # Get existing spaces plus explicitly enabled neural searches
        model_names = list(search_spaces.keys())  # Get list of available model names

        model_name = trial.suggest_categorical("model_name", model_names)  # Select model type via trial
        params = _runtime.suggest_hyperparameters_for_model(trial, model_name, search_spaces)  # Suggest hyperparameters

        try:  # Try to create and evaluate the model
            model = _runtime.create_model_from_params(
                model_name, params, config=config
            )  # Create model instance from params
            mean_f1 = _runtime.automl_cross_validate_model(
                model, X_train, y_train, cv_folds, trial, config=config
            )  # Cross-validate
            return mean_f1  # Return mean F1 score
        except _runtime.optuna.exceptions.TrialPruned:  # Handle Optuna pruning
            raise  # Re-raise pruning exception
        except Exception as e:  # Handle other errors gracefully
            _exit_if_coordinator_memory_exhaustion()
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}AutoML trial failed for {model_name}:"
                f" {e}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log the trial failure
            return None  # Optuna marks the trial FAIL and cannot rank it as a valid zero.
    except _runtime.optuna.exceptions.TrialPruned:
        raise
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_model_search(
    X_train,
    y_train,
    file_path,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Runs Optuna-based AutoML model search to find optimal classifier and hyperparameters.

    :param X_train: Training predictors before fold-local scaling (numpy array)
    :param y_train: Training target labels (numpy array)
    :param file_path: Path to the dataset file for logging
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (best_model_name, best_params, study) or (None, None, None) on failure
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        automl_n_trials = config.get("automl", {}).get("n_trials", 50)  # Get number of trials from config
        automl_timeout = config.get("automl", {}).get("timeout", 3600)  # Get timeout from config
        automl_cv_folds = config.get("automl", {}).get("cv_folds", 5)  # Get CV folds from config
        automl_random_state = config.get("automl", {}).get("random_state", 42)  # Get random state from config

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Starting AutoML model search with"
            f" {_runtime.BackgroundColors.CYAN}{automl_n_trials}{_runtime.BackgroundColors.GREEN}"
            f" trials...{_runtime.Style.RESET_ALL}"
        )  # Output search start message

        _runtime.optuna.logging.set_verbosity(_runtime.optuna.logging.WARNING)  # Suppress verbose Optuna logging

        sampler = _runtime.optuna.samplers.TPESampler(
            seed=automl_random_state
        )  # Create TPE sampler with deterministic seed
        pruner = _runtime.optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=2
        )  # Create median pruner for early stopping

        study = _runtime.optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner, study_name="automl_model_search"
        )  # Create Optuna study to maximize F1 score

        def objective_fn(trial):
            return _runtime.automl_objective(
                trial, X_train, y_train, automl_cv_folds, config=config
            )  # Create objective wrapper

        progress = _runtime.build_training_progress(
            "AutoML", "AutoML Model Search", automl_n_trials, "Trial", heartbeat=True, config=config
        )  # Track genuine completed Optuna trials with between-trial heartbeats.

        def report_completed_trial(
            completed_study, completed_trial
        ) -> None:  # Adapt Optuna's public completed-trial callback
            """
            Report one completed or pruned AutoML model-search trial.

            :param completed_study: Active public Optuna study.
            :param completed_trial: Public frozen trial that just finished.
            :return: None.
            """

            progress.report_unit(
                len(completed_study.trials)
            )  # Derive genuine progress from trials recorded by the public study API.

        _runtime.log_training_phase(
            "AutoML", "AutoML Model Search", "Training", "Started"
        )  # Mark Optuna trial execution as the AutoML training phase.
        with progress:  # Ensure between-trial heartbeats stop after every study outcome.
            study.optimize(
                objective_fn,
                n_trials=automl_n_trials,
                timeout=automl_timeout,
                n_jobs=1,
                callbacks=[report_completed_trial],
            )  # Run unchanged optimization with one public reporting callback.
        print(
            "AutoML model training CV",
            "seed",
            automl_random_state,
            "trial budget",
            automl_n_trials,
            "timeout per study",
            config.get("automl", {}).get("timeout", 3600),
            protocol.counts(study),
        )
        _runtime.log_training_phase(
            "AutoML", "AutoML Model Search", "Training", "Completed"
        )  # Mark search completion without implying later evaluation or export completion.

        completed_trials = [
            t for t in study.trials if t.state == _runtime.optuna.trial.TrialState.COMPLETE
        ]  # Get completed trials

        if not completed_trials:  # If no trials completed successfully
            print(
                f"{_runtime.BackgroundColors.RED}AutoML model search failed: no successful trials"
                f" completed.{_runtime.Style.RESET_ALL}"
            )  # Output failure message
            return (None, None, None)  # Return None tuple

        best_trial = study.best_trial  # Get the best trial
        best_model_name = best_trial.params.get("model_name", "Unknown")  # Extract best model name
        best_params = protocol.parameters(best_trial)

        pruned_count = len(
            [t for t in study.trials if t.state == _runtime.optuna.trial.TrialState.PRUNED]
        )  # Count pruned trials

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}AutoML Best Model:"
            f" {_runtime.BackgroundColors.CYAN}{best_model_name}{_runtime.Style.RESET_ALL}"
        )  # Output best model name
        print(
            f"{_runtime.BackgroundColors.GREEN}Best CV F1 Score:"
            f" {_runtime.BackgroundColors.CYAN}{study.best_value}{_runtime.Style.RESET_ALL}"
        )  # Output best F1 score using raw float precision
        print(
            f"{_runtime.BackgroundColors.GREEN}Best Parameters:"
            f" {_runtime.BackgroundColors.CYAN}{best_params}{_runtime.Style.RESET_ALL}"
        )  # Output best parameters
        print(
            f"{_runtime.BackgroundColors.GREEN}Trials: {_runtime.BackgroundColors.CYAN}{len(completed_trials)}"
            f" completed, {pruned_count} pruned{_runtime.Style.RESET_ALL}"
        )  # Output trial statistics

        return (best_model_name, best_params, study)  # Return best model info and study object
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def automl_stacking_objective(
    trial,
    X_train,
    y_train,
    cv_folds,
    candidate_models,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Optuna objective function for optimizing stacking ensemble configuration.

    :param trial: Optuna trial object
    :param X_train: Training features array
    :param y_train: Training target array (numpy)
    :param cv_folds: Number of cross-validation folds
    :param candidate_models: Dictionary mapping model names to parameter dicts
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Mean cross-validated F1 score (to maximize)
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        automl_random_state = config.get("automl", {}).get("random_state", 42)  # Get random state from config
        n_jobs = config.get("evaluation", {}).get("n_jobs", 1)  # Get n_jobs from config

        model_names = list(candidate_models.keys())  # Get list of candidate model names
        selected_models = []  # Initialize list for selected base learners

        for name in model_names:  # Iterate over each candidate model
            safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")  # Sanitize name for Optuna parameter
            include = trial.suggest_categorical(
                f"use_{safe_name}", [True, False]
            )  # Decide whether to include this model
            if include:  # If model is selected for inclusion
                selected_models.append(name)  # Add to selected list

        if len(selected_models) < 2:
            raise _runtime.optuna.exceptions.TrialPruned("A stack requires at least two base learners")

        meta_learner_name = trial.suggest_categorical(
            "meta_learner", ["Logistic Regression", "Random Forest", "Gradient Boosting"]
        )  # Select meta-learner type
        n_cv_splits = trial.suggest_int(
            "stacking_cv_splits", min(3, cv_folds), min(cv_folds, 10)
        )  # Select CV splits for stacking

        try:  # Try to build and evaluate stacking ensemble
            estimators = []  # Initialize base estimators list
            for name in selected_models:  # Build each selected base learner
                model_params = candidate_models[name]  # Get pre-optimized parameters
                model = _runtime.create_model_from_params(name, model_params, config=config)  # Create model instance
                safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")  # Sanitize estimator name
                estimators.append((safe_name, fold_estimator(model)))  # Add to estimators list

            if meta_learner_name == "Logistic Regression":  # Logistic Regression meta-learner
                meta_model = _runtime.classifier_catalog.module_for("Logistic Regression").create(
                    max_iter=1000, random_state=automl_random_state, n_jobs=n_jobs
                )  # Create LR meta-learner with parallel jobs
            elif meta_learner_name == "Random Forest":  # Random Forest meta-learner
                meta_model = _runtime.classifier_catalog.module_for("Random Forest").create(
                    n_estimators=50, random_state=automl_random_state, n_jobs=n_jobs
                )  # Create RF meta-learner
            else:  # Gradient Boosting meta-learner
                meta_model = _runtime.classifier_catalog.module_for("Gradient Boosting").create(
                    random_state=automl_random_state
                )  # Create GB meta-learner

            stacking = _runtime.StackingClassifier(
                estimators=estimators,
                final_estimator=meta_model,
                cv=_runtime.StratifiedKFold(n_splits=n_cv_splits, shuffle=True, random_state=automl_random_state),
                n_jobs=config.get("evaluation", {}).get("n_jobs", 1),
            )  # Create stacking classifier with sequential CV folds to prevent nested loky deadlock

            mean_f1 = _runtime.automl_cross_validate_model(
                stacking, X_train, y_train, cv_folds, trial, config=config
            )  # Cross-validate stacking
            return mean_f1  # Return mean F1 score

        except _runtime.optuna.exceptions.TrialPruned:  # Handle Optuna pruning
            raise  # Re-raise pruning exception
        except Exception as e:  # Handle other errors gracefully
            _exit_if_coordinator_memory_exhaustion()
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}AutoML stacking trial failed: {e}{_runtime.Style.RESET_ALL}"
            )  # Log the failure
            return None  # Failed estimators are ineligible for selection.
    except _runtime.optuna.exceptions.TrialPruned:
        raise
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_top_automl_models(
    study,
    top_n,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Extracts the top N unique models from an AutoML study based on F1 score.

    :param study: Completed Optuna study object
    :param top_n: Number of top models to extract
    :return: Dictionary mapping model names to their best parameters
    """

    try:
        completed = [
            t for t in study.trials if t.state == _runtime.optuna.trial.TrialState.COMPLETE
        ]  # Filter to completed trials only
        sorted_trials = sorted(completed, key=lambda t: t.value, reverse=True)  # Sort trials by score descending

        top_models = {}  # Initialize dictionary for top models

        for trial in sorted_trials:  # Iterate through sorted trials
            model_name = trial.params.get("model_name", "Unknown")  # Get model name from trial
            if model_name not in top_models:  # If this model type hasn't been added yet
                params = protocol.parameters(trial)
                top_models[model_name] = params  # Store best params for this model type
            if len(top_models) >= top_n:  # If we've collected enough models
                break  # Stop collecting

        return top_models  # Return dictionary of top models and their parameters
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_stacking_search(
    X_train,
    y_train,
    model_study,
    file_path,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Runs Optuna-based optimization to find the best stacking ensemble configuration.

    :param X_train: Scaled training features (numpy array)
    :param y_train: Training target labels (numpy array)
    :param model_study: Completed Optuna study from model search
    :param file_path: Path to the dataset file for logging
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (best_stacking_config, stacking_study) or (None, None) on failure
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Starting AutoML stacking search with"
            f" {_runtime.BackgroundColors.CYAN}{config.get('automl', {}).get('stacking_trials', 20)}{
                _runtime.BackgroundColors.GREEN
            }"
            f" trials...{_runtime.Style.RESET_ALL}"
        )  # Output search start message

        candidate_models = _runtime.extract_top_automl_models(
            model_study, top_n=config.get("automl", {}).get("stacking_top_n", 5)
        )  # Get top models from model search

        if len(candidate_models) < 2:  # If not enough candidate models
            print(
                f"{_runtime.BackgroundColors.YELLOW}Not enough candidate models for stacking search. Need at least 2,"
                f" got {len(candidate_models)}.{_runtime.Style.RESET_ALL}"
            )  # Output warning
            return (None, None)  # Return None tuple

        print(
            f"{_runtime.BackgroundColors.GREEN}Candidate base learners:"
            f" {_runtime.BackgroundColors.CYAN}{list(candidate_models.keys())}{_runtime.Style.RESET_ALL}"
        )  # Output candidate models

        _runtime.optuna.logging.set_verbosity(_runtime.optuna.logging.WARNING)  # Suppress verbose Optuna logging

        sampler = _runtime.optuna.samplers.TPESampler(
            seed=(config.get("automl", {}).get("random_state", 42) + 1) % (2**32)
        )  # Create sampler with different seed
        pruner = _runtime.optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)  # Create pruner

        stacking_study = _runtime.optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner, study_name="automl_stacking_search"
        )  # Create Optuna study for stacking optimization

        def objective_fn(trial):
            return _runtime.automl_stacking_objective(
                trial, X_train, y_train, config.get("automl", {}).get("cv_folds", 5), candidate_models, config=config
            )  # Create stacking objective wrapper

        stacking_trials = int(
            config.get("automl", {}).get("stacking_trials", 20)
        )  # Resolve the exact configured Optuna stacking-trial budget.
        progress = _runtime.build_training_progress(
            "AutoML", "AutoML Stacking Search", stacking_trials, "Trial", heartbeat=True, config=config
        )  # Track genuine completed stacking trials with between-trial heartbeats.

        def report_completed_stacking_trial(
            completed_study, completed_trial
        ) -> None:  # Adapt Optuna's public completed-trial callback
            """
            Report one completed or pruned AutoML stacking-search trial.

            :param completed_study: Active public Optuna stacking study.
            :param completed_trial: Public frozen trial that just finished.
            :return: None.
            """

            progress.report_unit(
                len(completed_study.trials)
            )  # Derive genuine progress from trials recorded by the public study API.

        _runtime.log_training_phase(
            "AutoML", "AutoML Stacking Search", "Training", "Started"
        )  # Mark stacking trial execution as a distinct AutoML training phase.
        with progress:  # Ensure between-trial heartbeats stop after every study outcome.
            stacking_study.optimize(
                objective_fn,
                n_trials=stacking_trials,
                timeout=config.get("automl", {}).get("timeout", 3600),
                n_jobs=1,
                callbacks=[report_completed_stacking_trial],
            )  # Run unchanged stacking optimization with one public reporting callback.
        print(
            "AutoML stacking training CV",
            "seed",
            (config.get("automl", {}).get("random_state", 42) + 1) % (2**32),
            "trial budget",
            stacking_trials,
            "timeout per study",
            config.get("automl", {}).get("timeout", 3600),
            protocol.counts(stacking_study),
        )
        _runtime.log_training_phase(
            "AutoML", "AutoML Stacking Search", "Training", "Completed"
        )  # Mark stacking search completion before held-out evaluation.

        completed = [
            t for t in stacking_study.trials if t.state == _runtime.optuna.trial.TrialState.COMPLETE
        ]  # Get completed trials

        if not completed:  # If no stacking trials completed
            print(
                f"{_runtime.BackgroundColors.YELLOW}AutoML stacking search: no successful"
                f" trials.{_runtime.Style.RESET_ALL}"
            )  # Output warning
            return (None, stacking_study)  # Preserve failed and pruned trial evidence.

        best_trial = stacking_study.best_trial  # Get best stacking trial
        best_config = {
            "meta_learner": best_trial.params.get("meta_learner"),  # Best meta-learner choice
            "stacking_cv_splits": best_trial.params.get("stacking_cv_splits"),  # Best CV splits
            "base_learners": [
                name
                for name in candidate_models.keys()
                if best_trial.params.get(f"use_{name.replace(' ', '_').replace('(', '').replace(')', '')}", False)
            ],  # Selected base learner names
            "base_learner_params": candidate_models,  # Parameters for each base learner
            "best_cv_f1": stacking_study.best_value,  # Best CV F1 score
        }  # Build best configuration dictionary

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}AutoML Best Stacking"
            f" Config:{_runtime.Style.RESET_ALL}"
        )  # Output header
        print(
            f"{_runtime.BackgroundColors.GREEN}  Meta-learner:"
            f" {_runtime.BackgroundColors.CYAN}{best_config['meta_learner']}{_runtime.Style.RESET_ALL}"
        )  # Output meta-learner
        print(
            f"{_runtime.BackgroundColors.GREEN}  Base learners:"
            f" {_runtime.BackgroundColors.CYAN}{best_config['base_learners']}{_runtime.Style.RESET_ALL}"
        )  # Output base learners
        print(
            f"{_runtime.BackgroundColors.GREEN}  CV splits:"
            f" {_runtime.BackgroundColors.CYAN}{best_config['stacking_cv_splits']}{_runtime.Style.RESET_ALL}"
        )  # Output CV splits
        print(
            f"{_runtime.BackgroundColors.GREEN}  Best CV F1:"
            f" {_runtime.BackgroundColors.CYAN}{best_config['best_cv_f1']}{_runtime.Style.RESET_ALL}"
        )  # Output best F1 using raw float precision

        return (best_config, stacking_study)  # Return best config and study
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def build_automl_stacking_model(
    best_config,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Builds a StackingClassifier from the best AutoML stacking configuration.

    :param best_config: Dictionary with best stacking configuration
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Configured StackingClassifier instance
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        estimators = []  # Initialize estimators list

        for name in best_config["base_learners"]:  # Iterate over selected base learners
            params = best_config["base_learner_params"].get(name, {})  # Get model parameters
            model = _runtime.create_model_from_params(name, params, config=config)  # Create model instance
            safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")  # Sanitize estimator name
            estimators.append((safe_name, fold_estimator(model)))  # Add to estimators list

        meta_learner_name = best_config["meta_learner"]  # Get meta-learner name

        if meta_learner_name == "Logistic Regression":  # Logistic Regression meta-learner
            meta_model = _runtime.classifier_catalog.module_for("Logistic Regression").create(
                max_iter=1000,
                random_state=config.get("automl", {}).get("random_state", 42),
                n_jobs=config.get("evaluation", {}).get("n_jobs", 1),
            )  # Create LR with parallel jobs
        elif meta_learner_name == "Random Forest":  # Random Forest meta-learner
            meta_model = _runtime.classifier_catalog.module_for("Random Forest").create(
                n_estimators=50,
                random_state=config.get("automl", {}).get("random_state", 42),
                n_jobs=config.get("evaluation", {}).get("n_jobs", 1),
            )  # Create RF
        else:  # Gradient Boosting meta-learner
            meta_model = _runtime.classifier_catalog.module_for("Gradient Boosting").create(
                random_state=config.get("automl", {}).get("random_state", 42)
            )  # Create GB

        stacking_model = _runtime.StackingClassifier(
            estimators=estimators,
            final_estimator=meta_model,
            cv=_runtime.StratifiedKFold(
                n_splits=best_config["stacking_cv_splits"],
                shuffle=True,
                random_state=config.get("automl", {}).get("random_state", 42),
            ),
            n_jobs=config.get("evaluation", {}).get("n_jobs", 1),
        )  # Create stacking classifier with sequential CV folds to prevent nested loky deadlock

        return stacking_model  # Return configured stacking model
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def evaluate_automl_model_on_test(
    model,
    model_name,
    X_train,
    y_train,
    X_test,
    y_test,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Trains and evaluates an AutoML-selected model on the held-out test set.

    :param model: Classifier instance to evaluate
    :param model_name: Name of the model for logging
    :param X_train: Training features array
    :param y_train: Training target labels
    :param X_test: Testing features array
    :param y_test: Testing target labels
    :param config: Configuration dictionary using global CONFIG when None.
    :return: Dictionary containing all evaluation metrics
    """

    try:
        start_time = _runtime.time.time()  # Record start time

        _runtime.log_training_phase(
            "AutoML", model_name, "Training", "Started"
        )  # Mark full-data AutoML model training separately from evaluation.
        _runtime.sys.stdout.flush()  # Flush stdout before model training to ensure logs are visible under nohup
        _runtime.fit_classifier_with_progress(
            model, X_train, y_train, "AutoML", model_name, config=config
        )  # Train once with exact public units or heartbeat-only reporting.
        _runtime.log_training_phase(
            "AutoML", model_name, "Training", "Completed"
        )  # Mark full-data fit completion without implying evaluation completion.
        _runtime.log_training_phase(
            "AutoML", model_name, "Prediction", "Started"
        )  # Mark held-out prediction as a separate phase.
        y_pred = model.predict(X_test)  # Generate predictions on test set
        _runtime.log_training_phase(
            "AutoML", model_name, "Prediction", "Completed"
        )  # Mark held-out prediction completion before metrics.

        elapsed = _runtime.time.time() - start_time  # Calculate elapsed training time

        _runtime.log_training_phase(
            "AutoML", model_name, "Metrics", "Started"
        )  # Mark held-out AutoML metric computation separately.
        acc, prec, rec, f1, fpr, fnr, macro_f1, per_class_f1 = _runtime.compute_classification_metrics(
            y_test,
            y_pred,
            # Compute canonical metrics and preserve exact encoded labels because AutoML retains no fitted
            # original-label
            # mapping.
        )

        roc_auc = None  # Initialize ROC-AUC as None
        try:  # Try to compute ROC-AUC
            if hasattr(model, "predict_proba"):  # If model supports probability predictions
                y_proba = model.predict_proba(X_test)  # Get probability predictions
                if len(_runtime.np.unique(y_test)) == 2:  # Separate files evaluation classification
                    roc_auc = _runtime.roc_auc_score(y_test, y_proba[:, 1])  # Compute separate files evaluation ROC-AUC
                else:  # Combined files evaluation classification
                    roc_auc = _runtime.roc_auc_score(
                        y_test, y_proba, multi_class="ovr", average="weighted"
                    )  # Compute combined files evaluation ROC-AUC
        except Exception:  # If ROC-AUC computation fails
            _exit_if_coordinator_memory_exhaustion()
            roc_auc = None  # Keep as None

        _runtime.log_training_phase(
            "AutoML", model_name, "Metrics", "Completed"
        )  # Mark held-out metrics completion before reporting.

        total_seconds = int(round(elapsed))  # Reuse elapsed as total seconds for reporting
        train_seconds = total_seconds  # Reuse total seconds as training time when only one timer exists
        exec_seconds = total_seconds  # Reuse total seconds as execution time when only one timer exists
        if (
            len(_runtime.np.unique(y_test)) == 2
        ):  # Determine evaluation mode from label cardinality when CONFIG not available
            evaluation_mode = "SeparateFiles"  # Use SeparateFiles for binary classification
        else:  # For multiclass predictions
            evaluation_mode = "MultiClass"  # Use MultiClass for multi-class evaluation
        msg = (  # Report explicit averaging semantics.
            f"{_runtime.BackgroundColors.GREEN}{model_name}: Mode {evaluation_mode} | Weighted F1-Score"
            f" {_runtime.BackgroundColors.CYAN}{f1}{_runtime.BackgroundColors.GREEN} | Macro F1-Score:"
            f" {_runtime.BackgroundColors.CYAN}{macro_f1}{_runtime.BackgroundColors.GREEN} | Accuracy:"
            f" {_runtime.BackgroundColors.CYAN}{acc}{_runtime.BackgroundColors.GREEN} | Weighted Precision:"
            f" {_runtime.BackgroundColors.CYAN}{prec}{_runtime.BackgroundColors.GREEN} | Weighted Recall:"
            f" {_runtime.BackgroundColors.CYAN}{rec}{_runtime.BackgroundColors.GREEN} | FPR:"
            f" {_runtime.BackgroundColors.CYAN}{fpr}{_runtime.BackgroundColors.GREEN} | FNR:"
            f" {_runtime.BackgroundColors.CYAN}{fnr}{_runtime.BackgroundColors.GREEN} | Training Time:"
            f" {_runtime.BackgroundColors.CYAN}{int(train_seconds)}s{_runtime.BackgroundColors.GREEN} | Execution Time:"
            f" {_runtime.BackgroundColors.CYAN}{int(exec_seconds)}s{_runtime.BackgroundColors.GREEN} | Total Time:"
            f" {_runtime.BackgroundColors.CYAN}{_runtime.calculate_execution_time(elapsed)}"
            f" ({total_seconds}s){_runtime.Style.RESET_ALL}"
        )
        print(msg)  # Output test results to console
        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT, msg
        )  # Send identical message to Telegram for remote monitoring of ratio experiment results

        return {  # Build and return metrics dictionary
            "accuracy": acc,  # Accuracy value
            "weighted_precision": prec,  # Support-weighted precision value.
            "weighted_recall": rec,  # Support-weighted recall value.
            "weighted_f1_score": f1,  # Authoritative support-weighted F1 value.
            "macro_f1_score": macro_f1,  # Unweighted mean per-class F1 value.
            "per_class_f1_scores": per_class_f1,  # Deterministic JSON over exact evaluated encoded labels.
            "roc_auc": roc_auc,  # ROC-AUC value
            "fpr": fpr,  # False positive rate
            "fnr": fnr,  # False negative rate
            "elapsed_time_s": int(round(elapsed)),  # Elapsed time in seconds
        }  # Return metrics dictionary
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def export_automl_search_history(
    study,
    output_dir,
    study_name,
    dataset_file,
    *,
    _runtime: AutomlPipelineRuntime,
    config=None,
):
    """
    Exports the Optuna study trial history to a CSV file.

    :param study: Completed Optuna study object
    :param output_dir: Directory path for saving the export file
    :param study_name: Name prefix for the output file
    :return: Path to the exported CSV file
    """

    try:
        if config is None:
            config = _runtime.CONFIG
        if dataset_file is not None:
            stacking_output_dir = _runtime.get_stacking_output_dir(dataset_file, config)
        else:
            fa_parent = None
            for p in _runtime.Path(output_dir).parents:
                if p.name == "Feature_Analysis":
                    fa_parent = str(p)
                    break
            if fa_parent is None:
                raise RuntimeError("Cannot derive Feature_Analysis root from output_dir for safe write")
            stacking_output_dir = str(
                (_runtime.Path(fa_parent).parent / config.get("stacking", {}).get("results_dir")).resolve()
            )
        _runtime.validate_output_path(stacking_output_dir, str(_runtime.Path(output_dir)))
        _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

        trials_data = []  # Initialize list for trial data

        for trial in study.trials:  # Iterate over all trials
            trial_entry = {  # Build entry for this trial
                "trial_number": trial.number,  # Trial index number
                "value": trial.value if trial.value is not None else None,  # Objective value (F1 score)
                "state": trial.state.name,  # Trial state (COMPLETE, PRUNED, FAIL)
                "duration_s": trial.duration.total_seconds() if trial.duration else None,  # Trial duration in seconds
            }  # Build basic trial entry
            trial_entry.update(trial.params)  # Add trial parameters to entry
            trials_data.append(trial_entry)  # Append to trials data list

        df = _runtime.pd.DataFrame(trials_data)  # Convert trials data to DataFrame
        from utils.run_metadata import annotate_hardware

        df = annotate_hardware(df, column="Report_Hardware")
        output_path = _runtime.os.path.join(output_dir, f"{study_name}_search_history.csv")  # Build output file path
        _runtime.generate_csv_and_image(
            df, output_path, is_visualizable=True, index=False
        )  # Save to CSV and generate PNG image
        from utils.stacking.automl_study_metadata import publish_study_trials

        publish_study_trials(study, output_path)  # Export exact trial distributions for offline analysis.

        print(
            f"{_runtime.BackgroundColors.GREEN}AutoML search history exported to:"
            f" {_runtime.BackgroundColors.CYAN}{output_path}{_runtime.Style.RESET_ALL}"
        )  # Output export confirmation

        return output_path  # Return the output file path
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def export_automl_best_config(
    best_model_name,
    best_params,
    test_metrics,
    stacking_config,
    output_dir,
    feature_names,
    dataset_file,
    *,
    _runtime: AutomlPipelineRuntime,
    config=None,
    search_summary=None,
):
    """
    Exports the best AutoML configuration and metrics to a JSON file.

    :param best_model_name: Name of the best model found
    :param best_params: Best hyperparameters dictionary
    :param test_metrics: Test set evaluation metrics dictionary
    :param stacking_config: Best stacking configuration dictionary (or None)
    :param output_dir: Directory path for saving the export file
    :param feature_names: List of feature names used
    :return: Path to the exported JSON file
    """

    try:
        if config is None:
            config = _runtime.CONFIG
        if dataset_file is not None:
            stacking_output_dir = _runtime.get_stacking_output_dir(dataset_file, config)
        else:
            fa_parent = None
            for p in _runtime.Path(output_dir).parents:
                if p.name == "Feature_Analysis":
                    fa_parent = str(p)
                    break
            if fa_parent is None:
                raise RuntimeError("Cannot derive Feature_Analysis root from output_dir for safe write")
            stacking_output_dir = str(
                (_runtime.Path(fa_parent).parent / config.get("stacking", {}).get("results_dir")).resolve()
            )
        _runtime.validate_output_path(stacking_output_dir, str(_runtime.Path(output_dir)))
        _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

        export_config = {  # Build configuration export dictionary
            "best_individual_model": {  # Best individual model section
                "model_name": best_model_name,  # Model name
                "hyperparameters": best_params,  # Model hyperparameters
                "test_metrics": {
                    k: v if not (isinstance(v, (int, float)) and v is None) else v for k, v in test_metrics.items()
                },  # Test metrics preserved with raw numeric precision
            },
            "best_stacking_config": stacking_config,  # Stacking configuration (may be None)
            "search_summary": search_summary,
            "automl_settings": {  # AutoML settings used
                "n_trials": config.get("automl", {}).get("n_trials", 50),  # Number of model search trials
                "stacking_trials": (
                    config.get("automl", {}).get("stacking_trials", 20)
                ),  # Number of stacking search trials
                "cv_folds": config.get("automl", {}).get("cv_folds", 5),  # Cross-validation folds
                "timeout_s": config.get("automl", {}).get("timeout", 3600),  # Timeout in seconds
                "random_state": config.get("automl", {}).get("random_state", 42),  # Random seed used
            },
            "feature_names": feature_names,  # Features used in training
            "n_features": len(feature_names),  # Number of features
        }  # Build complete config dictionary

        output_path = _runtime.os.path.join(
            output_dir,
            _runtime.Path(_results_filename(config)).stem + "_best_config.json",
        )  # Build output path

        if dataset_file is not None:
            stacking_output_dir = _runtime.get_stacking_output_dir(dataset_file, config)
        else:
            fa_parent = None
            for p in _runtime.Path(output_path).parents:
                if p.name == "Feature_Analysis":
                    fa_parent = str(p)
                    break
            if fa_parent is None:
                raise RuntimeError("Cannot derive Feature_Analysis root from output_path for safe write")
            stacking_output_dir = str(
                (_runtime.Path(fa_parent).parent / config.get("stacking", {}).get("results_dir")).resolve()
            )
        _runtime.validate_output_path(stacking_output_dir, output_path)

        with open(output_path, "w", encoding="utf-8") as f:  # Open file for writing
            _runtime.json.dump(export_config, f, indent=2, default=str)  # Write JSON with indentation

        print(
            f"{_runtime.BackgroundColors.GREEN}AutoML best configuration exported to:"
            f" {_runtime.BackgroundColors.CYAN}{output_path}{_runtime.Style.RESET_ALL}"
        )  # Output export confirmation

        return output_path  # Return the output file path
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def export_automl_best_model(
    model,
    scaler,
    output_dir,
    model_name,
    feature_names,
    dataset_file,
    *,
    _runtime: AutomlPipelineRuntime,
    config=None,
):
    """
    Exports the best AutoML model and scaler to disk using joblib.

    :param model: Trained best model instance
    :param scaler: Fitted StandardScaler instance
    :param output_dir: Directory path for saving model files
    :param model_name: Name of the model for file naming
    :param feature_names: List of feature names for metadata
    :return: Tuple (model_path, scaler_path)
    """

    try:
        if config is None:
            config = _runtime.CONFIG
        _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

        safe_name = _runtime.re.sub(r'[\\/*?:"<>|() ]', "_", str(model_name))  # Sanitize model name for filename
        model_path = _runtime.os.path.join(output_dir, f"AutoML_best_{safe_name}_model.joblib")  # Build model file path
        scaler_path = _runtime.os.path.join(
            output_dir, f"AutoML_best_{safe_name}_scaler.joblib"
        )  # Build scaler file path

        if dataset_file is not None:
            stacking_output_dir = _runtime.get_stacking_output_dir(dataset_file, config)
        else:
            fa_parent = None
            for p in _runtime.Path(output_dir).parents:
                if p.name == "Feature_Analysis":
                    fa_parent = str(p)
                    break
            if fa_parent is None:
                raise RuntimeError("Cannot derive Feature_Analysis root from output_dir for safe write")
            stacking_output_dir = str(
                (_runtime.Path(fa_parent).parent / config.get("stacking", {}).get("results_dir")).resolve()
            )
        _runtime.validate_output_path(stacking_output_dir, model_path)
        _runtime.dump(model, model_path)  # Export model to disk

        if scaler is not None:  # If scaler is provided
            _runtime.validate_output_path(stacking_output_dir, scaler_path)
            _runtime.dump(scaler, scaler_path)  # Export scaler to disk

        meta_path = _runtime.os.path.join(output_dir, f"AutoML_best_{safe_name}_meta.json")  # Build metadata file path
        meta = {  # Build metadata dictionary
            "model_name": model_name,  # Model name
            "features": feature_names,  # Feature names used
            "n_features": len(feature_names),  # Number of features
        }  # Metadata content

        _runtime.validate_output_path(stacking_output_dir, meta_path)
        with open(meta_path, "w", encoding="utf-8") as f:  # Open metadata file
            _runtime.json.dump(meta, f, indent=2)  # Write metadata JSON

        print(
            f"{_runtime.BackgroundColors.GREEN}AutoML best model exported to:"
            f" {_runtime.BackgroundColors.CYAN}{model_path}{_runtime.Style.RESET_ALL}"
        )  # Output export confirmation

        return (model_path, scaler_path)  # Return file paths
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def _build_automl_result_row(
    model_name: str,
    classifier_type: str,
    metrics: dict[str, Any],
    parameters: Any,
    dataset_identity: str,
    feature_names: list[str],
    n_train: int,
    n_test: int,
    config: dict[str, Any],
    trial_key: str,
    trial_default: int,
    *,
    resolve_augmentation_ratio: Callable[..., Any],
    json_dumps: Callable[..., str],
    normalize_metadata: Callable[[Any], Any],
) -> dict[str, Any]:
    """Build one ordered AutoML export row without owning runtime state."""
    return {
        "model": model_name,
        "dataset": dataset_identity,
        "feature_set": "AutoML",
        "classifier_type": classifier_type,
        "model_name": f"AutoML_{model_name}",
        "data_source": "Original",
        "experiment_id": None,
        "experiment_mode": "original_only",
        "augmentation_ratio": resolve_augmentation_ratio("original_only", None),
        "n_features": len(feature_names),
        "n_samples_train": n_train,
        "n_samples_test": n_test,
        "accuracy": metrics["accuracy"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1_score": metrics["weighted_f1_score"],
        "macro_f1_score": metrics["macro_f1_score"],
        "per_class_f1_scores": metrics["per_class_f1_scores"],
        "fpr": metrics["fpr"],
        "fnr": metrics["fnr"],
        "elapsed_time_s": metrics["elapsed_time_s"],
        "cv_method": (
            f"Optuna({config.get('automl', {}).get(trial_key, trial_default)} trials, "
            f"{config.get('automl', {}).get('cv_folds', 5)}-fold CV)"
        ),
        "top_features": json_dumps(feature_names),
        "rfe_ranking": None,
        "hyperparameters": json_dumps(normalize_metadata(parameters), sort_keys=True, allow_nan=False),
        "features_list": feature_names,
    }


def build_automl_results_list(
    best_model_name,
    best_params,
    individual_metrics,
    stacking_metrics,
    stacking_config,
    file_path,
    feature_names,
    n_train,
    n_test,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Builds the results list for AutoML CSV export matching existing results format.

    :param best_model_name: Name of the best individual model
    :param best_params: Best hyperparameters for the individual model
    :param individual_metrics: Metrics from individual model test evaluation
    :param stacking_metrics: Metrics from stacking model test evaluation (or None)
    :param stacking_config: Best stacking configuration (or None)
    :param file_path: Path to the dataset file
    :param feature_names: List of feature names
    :param n_train: Number of training samples
    :param n_test: Number of test samples
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of result dictionaries for CSV export
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        results = []  # Initialize results list
        path_is_directory = _runtime.resolve_path_represents_directory(
            str(file_path)
        )  # Resolve whether AutoML identity comes from a directory.
        dataset_identity = (
            _runtime.resolve_canonical_dataset_identity(str(file_path), True)
            if path_is_directory
            else _runtime.os.path.relpath(file_path)
        )  # Resolve AutoML result-row dataset identity by path scope.

        individual_entry = _build_automl_result_row(
            best_model_name,
            "AutoML_Individual",
            individual_metrics,
            best_params,
            dataset_identity,
            feature_names,
            n_train,
            n_test,
            config,
            "n_trials",
            50,
            resolve_augmentation_ratio=_runtime.resolve_persisted_augmentation_ratio,
            json_dumps=_runtime.json.dumps,
            normalize_metadata=_runtime.normalize_metadata_for_json,
        )
        results.append(individual_entry)  # Add to results list

        if stacking_metrics is not None and stacking_config is not None:  # If stacking results are available
            stacking_entry = _build_automl_result_row(
                "StackingClassifier",
                "AutoML_Stacking",
                stacking_metrics,
                stacking_config,
                dataset_identity,
                feature_names,
                n_train,
                n_test,
                config,
                "stacking_trials",
                20,
                resolve_augmentation_ratio=_runtime.resolve_persisted_augmentation_ratio,
                json_dumps=_runtime.json.dumps,
                normalize_metadata=_runtime.normalize_metadata_for_json,
            )
            results.append(stacking_entry)  # Add stacking to results list

        return results  # Return results list
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def _write_automl_results(output_path, results_list, config, _runtime):
    """Publish the existing CSV and image schema at a validated destination."""
    df = _runtime.pd.DataFrame(results_list)  # Convert results to DataFrame
    column_order = list(config.get("stacking", {}).get("results_csv_columns", []))  # Use canonical column ordering
    existing_columns = [col for col in column_order if col in df.columns]  # Filter to existing columns
    df = df[existing_columns + [c for c in df.columns if c not in existing_columns]]  # Reorder columns

    df = _runtime.add_hardware_column(df, existing_columns)  # Add hardware specifications column

    _runtime.generate_csv_and_image(
        df, str(output_path), is_visualizable=True, index=False, encoding="utf-8"
    )  # Save AutoML results CSV and generate PNG image
    from utils import provenance

    if provenance.enabled():
        provenance.record_output(output_path)

    print(
        f"\n{_runtime.BackgroundColors.GREEN}AutoML results saved to:"
        f" {_runtime.BackgroundColors.CYAN}{output_path}{_runtime.Style.RESET_ALL}"
    )  # Output save confirmation


def _results_filename(config: dict) -> str:
    """Prevent a result export from replacing a study, configuration or model."""
    from pathlib import Path

    name = config.get("automl", {}).get("results_filename", "AutoML_Results.csv")
    reserved = {"model_search_search_history.csv", "stacking_search_search_history.csv"}
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or Path(name).suffix.lower() != ".csv"
        or name.lower() in reserved
    ):
        raise ValueError("automl.results_filename must be a standalone CSV filename distinct from trial histories")
    return name


def _artifact_directory(file, target, names, config, runtime):
    """Keep corrected outputs distinct from historical exports and other predictor sets."""
    from hashlib import sha256

    run = config.get("stacking", {}).get("experiment_run", 1)
    settings = [
        config.get("automl", {}),
        config.get("evaluation", {}).get("random_state", 42),
        config.get("stacking", {}).get("enabled_classifiers"),
        config.get("models", {}),
    ]
    identity = runtime.json.dumps([str(file), run, target, names, settings], default=str, sort_keys=True).encode()
    root = runtime.Path(runtime.get_stacking_output_dir(file, config))
    directory = root / "AutoML" / ("Predictors-v4-training-search-" + sha256(identity).hexdigest()[:24])
    directory.resolve().relative_to(root.resolve())
    return directory


def save_automl_results(
    csv_path,
    results_list,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Saves AutoML results to a dedicated CSV file in the Feature_Analysis/AutoML directory.

    :param csv_path: Path to the original dataset CSV file
    :param results_list: List of result dictionaries to save
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        if not results_list:  # If no results to save
            return  # Exit early

        dataset_root = _runtime.resolve_dataset_root_path(
            str(csv_path)
        )  # Resolve AutoML output root from file or directory input.
        automl_dir = dataset_root / "Feature_Analysis" / "AutoML"  # Build AutoML output directory from dataset root.
        _runtime.os.makedirs(automl_dir, exist_ok=True)  # Ensure directory exists
        output_path = automl_dir / config.get("automl", {}).get(
            "results_filename", "AutoML_Results.csv"
        )  # Build output file path

        _write_automl_results(output_path, results_list, config, _runtime)
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_stacking_phase(
    X_train_scaled,
    y_train_arr,
    X_test_scaled,
    y_test_arr,
    model_study,
    file,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Run AutoML stacking search and evaluation phase if stacking trials are enabled.

    :param X_train_scaled: Scaled training features
    :param y_train_arr: Training target as numpy array
    :param X_test_scaled: Scaled test features
    :param y_test_arr: Test target as numpy array
    :param model_study: Optuna study from model search phase
    :param file: Path to the dataset file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple of (stacking_config, stacking_metrics, stacking_study)
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        stacking_config = None  # Initialize stacking config as None
        stacking_metrics = None  # Initialize stacking metrics as None
        stacking_study = None  # Initialize stacking study as None

        if config.get("automl", {}).get("stacking_trials", 20) > 0:  # If stacking search is enabled
            stacking_config, stacking_study = _runtime.run_automl_stacking_search(
                X_train_scaled, y_train_arr, model_study, file, config=config
            )  # Run stacking search optimization

            if stacking_config is not None:  # If stacking search succeeded
                best_stacking_model = _runtime.build_automl_stacking_model(
                    stacking_config, config=config
                )  # Build best stacking model

                print(
                    f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Evaluating AutoML best"
                    f" stacking model on test set...{_runtime.Style.RESET_ALL}"
                )  # Output evaluation message

                stacking_metrics = _runtime.evaluate_automl_model_on_test(
                    best_stacking_model,
                    "AutoML_Stacking",
                    X_train_scaled,
                    y_train_arr,
                    X_test_scaled,
                    y_test_arr,
                    config=config,
                )  # Evaluate stacking model on test set

        return stacking_config, stacking_metrics, stacking_study  # Return stacking results tuple
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def export_automl_pipeline_artifacts(
    model_study,
    stacking_study,
    stacking_config,
    stacking_metrics,
    best_model_name,
    best_params,
    individual_metrics,
    best_individual_model,
    scaler,
    file,
    feature_names,
    X_train_scaled,
    y_train_arr,
    automl_output_dir,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
    fitted_stacking=None,
):
    """
    Export all AutoML pipeline artifacts including search history, configs, and models.

    :param model_study: Optuna study from model search phase
    :param stacking_study: Optuna study from stacking search phase or None
    :param stacking_config: Best stacking configuration or None
    :param stacking_metrics: Stacking evaluation metrics or None
    :param best_model_name: Name of the best individual model
    :param best_params: Best individual model parameters
    :param individual_metrics: Individual model evaluation metrics
    :param best_individual_model: Best individual model instance
    :param scaler: Fitted scaler for feature transformation
    :param file: Path to the dataset file
    :param feature_names: List of feature column names
    :param X_train_scaled: Scaled training features
    :param y_train_arr: Training target as numpy array
    :param automl_output_dir: Output directory for AutoML artifacts
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.export_automl_search_history(
            model_study, automl_output_dir, "model_search", dataset_file=file, config=config
        )  # Export model search history

        if stacking_study is not None:  # If stacking study exists
            _runtime.export_automl_search_history(
                stacking_study, automl_output_dir, "stacking_search", dataset_file=file, config=config
            )  # Export stacking search history

        _runtime.export_automl_best_config(
            best_model_name,
            best_params,
            individual_metrics,
            stacking_config,
            automl_output_dir,
            feature_names,
            dataset_file=file,
            config=config,
            search_summary=protocol.summary(config, model_study, stacking_study),
        )  # Export best configuration to file

        _runtime.log_training_phase(
            "AutoML", best_model_name, "Model export", "Started"
        )  # Mark best individual model export separately from training and metrics.
        _runtime.export_automl_best_model(
            best_individual_model,
            scaler,
            automl_output_dir,
            best_model_name,
            feature_names,
            dataset_file=file,
            config=config,
        )  # Export best individual model to file
        _runtime.log_training_phase(
            "AutoML", best_model_name, "Model export", "Completed"
        )  # Mark best individual model export completion.

        if stacking_config is not None and stacking_metrics is not None:  # If stacking was successful
            if fitted_stacking is None:
                # Compatibility for direct callers that supplied only the historical configuration.
                best_stacking_model_final = _runtime.build_automl_stacking_model(stacking_config, config=config)
                _runtime.fit_classifier_with_progress(
                    best_stacking_model_final, X_train_scaled, y_train_arr, "AutoML", "AutoML_Stacking", config=config
                )
                stack_scaler = scaler
            else:
                from sklearn.preprocessing import StandardScaler

                best_stacking_model_final = fitted_stacking
                # Each base pipeline owns its scaler. Preserve the external scaler interface.
                stack_scaler = StandardScaler(with_mean=False, with_std=False).fit(X_train_scaled)
            _runtime.log_training_phase(
                "AutoML", "AutoML_Stacking", "Model export", "Started"
            )  # Mark final stacking model export separately.
            _runtime.export_automl_best_model(
                best_stacking_model_final,
                stack_scaler,
                automl_output_dir,
                "AutoML_Stacking",
                feature_names,
                dataset_file=file,
                config=config,
            )  # Export best stacking model to file
            _runtime.log_training_phase(
                "AutoML", "AutoML_Stacking", "Model export", "Completed"
            )  # Mark final stacking model export completion.
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_model_search_and_eval(
    X_train_scaled,
    y_train_arr,
    X_test_scaled,
    y_test_arr,
    file,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Executes AutoML phase 1 model search, instantiates the best model, and evaluates it on the test set.

    :param X_train_scaled: Scaled training feature matrix
    :param y_train_arr: Training target labels as numpy array
    :param X_test_scaled: Scaled test feature matrix
    :param y_test_arr: Test target labels as numpy array
    :param file: Path to the dataset file for logging context
    :return: Tuple (best_model_name, best_params, model_study, best_individual_model, individual_metrics) or None if
        search fails
    """

    try:
        best_model_name, best_params, model_study = _runtime.run_automl_model_search(
            X_train_scaled, y_train_arr, file
        )  # Run Optuna-based model search to find best model and hyperparameters

        if best_model_name is None:  # If model search found no valid model
            print(
                f"{_runtime.BackgroundColors.RED}AutoML pipeline aborted: model search"
                f" failed.{_runtime.Style.RESET_ALL}"
            )  # Output failure message to terminal
            return None  # Signal caller to abort pipeline

        best_individual_model = _runtime.create_model_from_params(
            best_model_name, best_params
        )  # Instantiate best model using found parameters

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Evaluating AutoML best individual"
            f" model on test set...{_runtime.Style.RESET_ALL}"
        )  # Output evaluation start message

        individual_metrics = _runtime.evaluate_automl_model_on_test(
            best_individual_model, best_model_name, X_train_scaled, y_train_arr, X_test_scaled, y_test_arr
        )  # Evaluate the instantiated best individual model on the held-out test set

        return (
            best_model_name,
            best_params,
            model_study,
            best_individual_model,
            individual_metrics,
        )  # Return all search and evaluation artifacts
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def _automl_columns(df, config, runtime):
    """Select names on a zero-row view to avoid copying the entire population."""
    from utils.stacking.target_resolution import resolve_target

    target = resolve_target(df, config).column
    schema = df.iloc[:0].drop(columns=[target])
    names = [c for c in schema.select_dtypes(include=runtime.np.number) if not runtime.is_lstm_metadata_column(c)]
    if not names:
        raise ValueError("AutoML requires at least one numeric predictor after target exclusion")
    return target, names


def prepare_automl_training_data(
    df,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Extracts features and target from DataFrame, validates class count, scales and splits data for AutoML.

    :param df: Preprocessed DataFrame with a resolvable classification target
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (X_train_scaled, X_test_scaled, y_train_arr, y_test_arr, scaler) or None if target has fewer than 2
        classes
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        target, names = _automl_columns(df, config, _runtime)
        y = df[target]
        if y.isna().any():
            raise ValueError("AutoML target contains missing labels")
        X_full = df[names]

        if len(_runtime.np.unique(y)) < 2:  # If target has fewer than 2 unique classes
            print(
                f"{_runtime.BackgroundColors.RED}AutoML: Target has only one class. Skipping.{_runtime.Style.RESET_ALL}"
            )  # Output single-class error message
            return None  # Signal caller to abort the pipeline

        X_train_scaled, X_test_scaled, y_train, y_test, scaler, _ = _runtime.scale_and_split(
            X_full, y, config=config
        )  # Scale features and split into train/test sets

        y_train_arr = _runtime.np.asarray(y_train)  # Convert training target to numpy array for model compatibility
        y_test_arr = _runtime.np.asarray(y_test)  # Convert test target to numpy array for model compatibility

        return (X_train_scaled, X_test_scaled, y_train_arr, y_test_arr, scaler)  # Return prepared training data tuple
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def print_automl_pipeline_header(
    file,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Prints the formatted header block for the AutoML pipeline execution.

    :param file: Path to the dataset file whose basename is shown in the header
    :return: None
    """

    try:
        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}{'='*80}{_runtime.Style.RESET_ALL}"
        )  # Print top separator line
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}AutoML Pipeline -"
            f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(file)}{_runtime.Style.RESET_ALL}"
        )  # Print pipeline title with dataset filename
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}{'='*80}{_runtime.Style.RESET_ALL}\n"
        )  # Print bottom separator line
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


@protocol.fold_scope()
def run_automl_pipeline(
    file,
    df,
    feature_names,
    data_source_label,
    config,
    *,
    _runtime: AutomlPipelineRuntime,
):
    """
    Runs the complete AutoML pipeline: model search, stacking optimization, evaluation, and export.

    :param file: Path to the dataset file being processed
    :param df: Preprocessed DataFrame with features and target
    :param feature_names: List of feature column names
    :param data_source_label: Label identifying the data source
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary containing AutoML results, or None on failure
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        target, feature_names = _automl_columns(df, config, _runtime)
        parent = _artifact_directory(file, target, feature_names, config, _runtime)
        filename = _results_filename(config)

        _runtime.print_automl_pipeline_header(file)  # Print AutoML pipeline header with dataset filename

        automl_start = _runtime.time.time()  # Record pipeline start time

        _runtime.log_training_phase(
            "AutoML", "AutoML", "Model preparation", "Started"
        )  # Mark AutoML split and scaling preparation separately from trials.
        with protocol.raw_split():
            training_data = _runtime.prepare_automl_training_data(df, config=config)
        if training_data is None:  # If preparation failed due to insufficient classes
            _runtime.log_training_phase(
                "AutoML", "AutoML", "Model preparation", "Skipped (insufficient classes)"
            )  # Close the preparation phase truthfully before early return.
            return None  # Abort pipeline early

        X_train_raw, X_test_raw, y_train_arr, y_test_arr, scaler = training_data
        _runtime.log_training_phase(
            "AutoML", "AutoML", "Model preparation", "Completed"
        )  # Mark AutoML preparation completion before trial execution.

        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT, f"Starting AutoML pipeline for {_runtime.os.path.basename(file)}"
        )  # Notify via Telegram

        # Neither study receives holdout arrays, predictions or metrics.
        best_model_name, best_params, model_study = _runtime.run_automl_model_search(
            X_train_raw, y_train_arr, file, config
        )
        if best_model_name is None:
            return None
        stacking_config = stacking_study = stacking_metrics = fitted_stacking = None
        if config.get("automl", {}).get("stacking_trials", 20) > 0 and model_study is not None:
            stacking_config, stacking_study = _runtime.run_automl_stacking_search(
                X_train_raw, y_train_arr, model_study, file, config=config
            )
        best_individual_model = _runtime.create_model_from_params(best_model_name, best_params, config)
        if stacking_config is not None:
            fitted_stacking = _runtime.build_automl_stacking_model(stacking_config, config=config)
        print("AutoML choices frozen. Starting final holdout evaluation.")
        individual_metrics = _runtime.evaluate_automl_model_on_test(
            best_individual_model,
            best_model_name,
            scaler.transform(X_train_raw),
            y_train_arr,
            scaler.transform(X_test_raw),
            y_test_arr,
            config=config,
        )
        if fitted_stacking is not None:
            stacking_metrics = _runtime.evaluate_automl_model_on_test(
                fitted_stacking, "AutoML_Stacking", X_train_raw, y_train_arr, X_test_raw, y_test_arr, config=config
            )
            protocol.record_oof(fitted_stacking.cv, y_train_arr)

        # Even an identical search budget can yield different completed trials at timeout.
        # Reserve an empty directory so a failed export cannot inherit another attempt's stack.
        from tempfile import mkdtemp

        parent.mkdir(parents=True, exist_ok=True)
        automl_output_dir = mkdtemp(prefix="attempt-", dir=parent)
        output = _runtime.Path(automl_output_dir) / filename
        print(f"AutoML export directory: {automl_output_dir}")
        _runtime.export_automl_pipeline_artifacts(
            model_study,
            stacking_study,
            stacking_config,
            stacking_metrics,
            best_model_name,
            best_params,
            individual_metrics,
            best_individual_model,
            scaler,
            file,
            feature_names,
            X_train_raw,
            y_train_arr,
            automl_output_dir,
            config=config,
            fitted_stacking=fitted_stacking,
        )  # Export all AutoML artifacts (search history, config, models)

        results_list = _runtime.build_automl_results_list(
            best_model_name,
            best_params,
            individual_metrics,
            stacking_metrics,
            stacking_config,
            file,
            feature_names,
            len(y_train_arr),
            len(y_test_arr),
            config=config,
        )  # Build results list for CSV

        _write_automl_results(output, results_list, config, _runtime)
        _runtime.log_training_phase(
            "AutoML", "AutoML", "Cache persistence", "Skipped (AutoML uses result export)"
        )  # Record that AutoML has no classifier resume-cache write path.
        _runtime.log_training_phase(
            "AutoML", "AutoML", "Explainability", "Skipped (not used by AutoML)"
        )  # Record that this AutoML pipeline has no explainability phase.

        automl_elapsed = _runtime.time.time() - automl_start  # Calculate total AutoML pipeline time

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}AutoML pipeline completed in"
            f" {_runtime.BackgroundColors.CYAN}{_runtime.calculate_execution_time(0, automl_elapsed)}{
                _runtime.Style.RESET_ALL
            }"
        )  # Output completion message

        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT,
            f"AutoML pipeline completed for {_runtime.os.path.basename(file)} in"
            f" {_runtime.calculate_execution_time(0, automl_elapsed)}. Best model: {best_model_name} (weighted F1:"
            f" {individual_metrics['weighted_f1_score']})",
        )  # Send Telegram notification with authoritative weighted F1.

        return {  # Return AutoML results summary
            "best_model_name": best_model_name,  # Best model name
            "best_params": best_params,  # Best parameters
            "individual_metrics": individual_metrics,  # Individual model metrics
            "stacking_config": stacking_config,  # Stacking configuration
            "stacking_metrics": stacking_metrics,  # Stacking metrics
        }  # Return results dictionary
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
