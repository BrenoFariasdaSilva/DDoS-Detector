"""Feature matrix preparation for Stacking."""

from __future__ import annotations

from classifiers import catalog as classifier_catalog
from collections.abc import Callable
from colorama import Style
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import StratifiedKFold
from training_progress import interactive_terminal_attached
from typing import Any
from utils.stacking import feature_sets
import pandas as pd
import re
import sys


def sanitize_feature_name(name: str, *, send_exception_via_telegram: Any) -> str:
    """
    Normalize a single feature name for whitespace-agnostic, case-insensitive comparison only.

    :param name: Raw feature name string to normalize for comparison.
    :return: Normalized lowercase feature name string suitable for comparison only.
    """

    try:
        if not isinstance(name, str):  # Verify the input is a string before processing
            name = str(name)  # Convert non-string input to string for safe normalization
        name = re.sub(
            r"[\u200b\u200c\u200d\ufeff\u00a0\u2060\u2028\u2029]", "", name
        )  # Remove invisible and zero-width unicode characters
        name = name.strip()  # Strip leading and trailing whitespace from the name
        name = re.sub(r" +", " ", name)  # Collapse multiple consecutive spaces into a single space
        return name.lower()  # Return lowercase form for case-insensitive comparison only
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def sanitize_and_verify_feature_selections(
    ga_selected_features,
    rfe_selected_features,
    extra_trees_selected_features,
    feature_names,
    config=None,
    *,
    CONFIG: dict,
    sanitize_feature_names: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
    verify_selected_features_exist: Callable[..., Any],
):
    """
    Sanitize and verify GA, RFE, and Extra Trees feature selections against available features.

    :param ga_selected_features: Features selected by genetic algorithm
    :param rfe_selected_features: Features selected by RFE
    :param extra_trees_selected_features: Features selected by Extra Trees
    :param feature_names: List of available feature names
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple of (sanitized_ga_features, sanitized_rfe_features, sanitized_extra_trees_features)
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        if ga_selected_features:  # If GA features are provided
            ga_selected_features = sanitize_feature_names(ga_selected_features)  # Sanitize GA feature names
        if rfe_selected_features:  # If RFE features are provided
            rfe_selected_features = sanitize_feature_names(rfe_selected_features)  # Sanitize RFE feature names
        if extra_trees_selected_features:  # If Extra Trees features are provided
            extra_trees_selected_features = sanitize_feature_names(
                extra_trees_selected_features
            )  # Sanitize Extra Trees feature names

        try:  # Verify GA features exist in dataset
            if ga_selected_features:  # If GA features remain after sanitization
                ga_selected_features = verify_selected_features_exist(
                    ga_selected_features, feature_names, "GA"
                )  # Verify GA features exist
        except ValueError as e:  # All GA features missing from dataset
            verbose_output(str(e), config=config)  # Log warning about missing GA features
            ga_selected_features = []  # Reset GA features to empty list

        try:  # Verify RFE features exist in dataset
            if rfe_selected_features:  # If RFE features remain after sanitization
                rfe_selected_features = verify_selected_features_exist(
                    rfe_selected_features, feature_names, "RFE"
                )  # Verify RFE features exist
        except ValueError as e:  # All RFE features missing from dataset
            verbose_output(str(e), config=config)  # Log warning about missing RFE features
            rfe_selected_features = []  # Reset RFE features to empty list

        try:  # Verify Extra Trees features exist in dataset
            if extra_trees_selected_features:  # If Extra Trees features remain after sanitization
                extra_trees_selected_features = verify_selected_features_exist(
                    extra_trees_selected_features, feature_names, "Extra Trees"
                )  # Verify Extra Trees features exist
        except ValueError as e:  # All Extra Trees features missing from dataset
            verbose_output(str(e), config=config)  # Log warning about missing Extra Trees features
            extra_trees_selected_features = []  # Reset Extra Trees features to empty list

        return (
            ga_selected_features,
            rfe_selected_features,
            extra_trees_selected_features,
        )  # Return cleaned and verified feature selections
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def build_evaluation_stacking_model(base_models, config=None, *, CONFIG: dict, send_exception_via_telegram: Any):
    """
    Build a StackingClassifier from base models excluding SVM.

    :param base_models: Dictionary of base models
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: StackingClassifier instance
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        estimators = [
            (name, model) for name, model in base_models.items() if name != "SVM"
        ]  # Define estimators list excluding SVM which is incompatible with stacking
        random_state = config.get("evaluation", {}).get(
            "random_state", 42
        )  # Use the active run seed for stacking internals.

        stacking_model = StackingClassifier(
            estimators=estimators,
            final_estimator=classifier_catalog.module_for("Random Forest").create(
                n_estimators=50, random_state=random_state, n_jobs=config.get("evaluation", {}).get("n_jobs", 1)
            ),
            cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state),
            n_jobs=config.get("evaluation", {}).get("n_jobs", 1),
        )  # Define the Stacking Classifier model with sequential CV folds to prevent nested loky deadlock

        return stacking_model  # Return the constructed stacking model
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def assemble_feature_sets(
    X_train_scaled,
    X_test_scaled,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    file,
    feature_sets_config=None,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    apply_pca_transformation: Callable[..., Any],
    assert_predictive_feature_schema: Callable[..., Any],
    get_feature_subset: Callable[..., Any],
    sanitize_feature_name: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Build feature sets dictionary from configurable feature selection strategies.

    Supports an additive explicit feature set alongside independent per-strategy
    toggles (full, GA, PCA, RFE, Extra Trees). When explicit_features is non-empty it is
    included as an additional entry; all strategy toggles remain fully independent.
    To evaluate ONLY the explicit feature set the caller must disable all toggles.

    :param X_train_scaled: Scaled training features
    :param X_test_scaled: Scaled test features
    :param feature_names: List of all feature names
    :param ga_selected_features: GA selected features
    :param pca_n_components: Number of PCA components
    :param rfe_selected_features: RFE selected features
    :param extra_trees_selected_features: Extra Trees selected features
    :param file: Path to dataset file (for PCA artifact lookup)
    :param feature_sets_config: Optional dict controlling which strategies to use
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Sorted dictionary mapping feature set names to (X_train, X_test, feature_names) tuples
    """

    try:
        return feature_sets.assemble_feature_sets(
            X_train_scaled,
            X_test_scaled,
            feature_names,
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
            file,
            feature_sets_config,
            config,
            BackgroundColors=BackgroundColors,
            CONFIG=CONFIG,
            Style=Style,
            apply_pca_transformation=apply_pca_transformation,
            assert_predictive_feature_schema=assert_predictive_feature_schema,
            get_feature_subset=get_feature_subset,
            sanitize_feature_name=sanitize_feature_name,
            verbose_output=verbose_output,
        )
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def align_feature_names_to_array(X_subset, feature_names, label, *, BackgroundColors: Any):
    """
    Align a feature name list to match the number of columns in a feature array.

    :param X_subset: Feature array whose column count is the authoritative shape.
    :param feature_names: List of feature names to align against the array shape.
    :param label: Label string used in the warning message to identify which array is being aligned.
    :return: Feature name list whose length exactly matches X_subset.shape[1].
    """

    n_features_array = X_subset.shape[1]  # Get the number of columns in the feature array
    n_features_names = len(feature_names)  # Get the number of provided feature names

    if n_features_array == n_features_names:  # Verify if sizes already match
        return feature_names  # Return unchanged list when sizes are equal

    print(
        f"{BackgroundColors.YELLOW}[WARNING] Feature name/array mismatch in {label}: "
        f"array has {n_features_array} columns, names list has {n_features_names} entries. "
        f"Applying safe alignment.{Style.RESET_ALL}"
    )  # Log the mismatch details and alignment action

    if n_features_names > n_features_array:  # Verify if names list is longer than array columns
        return feature_names[:n_features_array]  # Truncate names list to match array column count

    extra_names = [
        f"feature_{i}" for i in range(n_features_names, n_features_array)
    ]  # Generate synthetic names for missing indices
    return feature_names + extra_names  # Extend names list with synthetic entries to match array column count


def convert_subset_to_dataframes(
    X_train_subset, X_test_subset, subset_feature_names, *, align_feature_names_to_array: Callable[..., Any]
):
    """
    Convert training and test feature arrays to DataFrames using the provided feature name list.

    :param X_train_subset: Training feature array to wrap in a DataFrame.
    :param X_test_subset: Test feature array to wrap in a DataFrame.
    :param subset_feature_names: List of column names to assign to both DataFrames.
    :return: Tuple of (X_train_df, X_test_df) DataFrames with named columns.
    """

    train_names = align_feature_names_to_array(
        X_train_subset, subset_feature_names, "X_train_subset"
    )  # Align feature names to training array shape
    test_names = align_feature_names_to_array(
        X_test_subset, subset_feature_names, "X_test_subset"
    )  # Align feature names to test array shape

    X_train_df = pd.DataFrame(
        X_train_subset, columns=train_names, copy=False
    )  # Wrap training features without requesting an additional copy
    X_test_df = pd.DataFrame(
        X_test_subset, columns=test_names, copy=False
    )  # Wrap test features without requesting an additional copy

    return X_train_df, X_test_df  # Return DataFrames with named columns


def initialize_evaluation_run_state(base_models, feature_sets, data_source_label, stacking_enabled=True, *, tqdm: Any):
    """
    Build the individual model map, compute total evaluation steps, create the progress bar, and initialize result
    containers.

    :param base_models: Dictionary of base model name to model instance pairs used for individual evaluation.
    :param feature_sets: Ordered dictionary of feature set name to (X_train_subset, X_test_subset, feature_names)
        tuples.
    :param data_source_label: String label for the current data source displayed in the progress bar description.
    :return: Tuple of (individual_models, total_steps, progress_bar, all_results, current_combination) ready for the
        evaluation loop.
    """

    individual_models = {
        k: v for k, v in base_models.items()
    }  # Use the base models (with hyperparameters applied) for individual evaluation

    total_steps = len(feature_sets) * len(individual_models)  # Total steps: individual models only by default
    if stacking_enabled:  # Count one extra step per feature set only when stacking is enabled
        total_steps += len(feature_sets)

    progress_bar = tqdm(
        total=total_steps,
        desc=f"{data_source_label} Data",
        file=sys.stdout,
        disable=not interactive_terminal_attached(sys.stdout),
    )  # Render evaluation progress interactively only on an attached terminal

    all_results: dict[Any, Any] = {}  # Dictionary to store results: (feature_set, model_name) -> result_entry

    current_combination = 1  # Counter for combination index

    return (
        individual_models,
        total_steps,
        progress_bar,
        all_results,
        current_combination,
    )  # Return all initialized evaluation state variables
