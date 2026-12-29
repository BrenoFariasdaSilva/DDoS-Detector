"""Feature-set validation and construction with injected PCA and feature selection collaborators.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

from collections import Counter
from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion


def verify_selected_features_exist(
    selected_features,
    dataset_columns,
    method_name,
    *,
    BackgroundColors,
    Style,
    sanitize_feature_name,
):
    """
    Verify that features selected by a feature-selection method exist in the dataset columns.

    :param selected_features: list of selected feature names (strings)
    :param dataset_columns: list of dataset column names (strings)
    :param method_name: human-friendly method name (e.g., 'GA', 'RFE', 'PCA')
    :return: filtered list of valid feature names mapped to original dataset column names
    """

    if selected_features is None:  # Verify selected_features is not None before processing
        # Raise with method context for diagnostics
        raise ValueError(f"No selected features provided for {method_name}.")
    if not isinstance(selected_features, (list, tuple)):  # Verify selected_features is a list or tuple
        raise ValueError("selected_features must be a list or tuple")  # Raise with type mismatch details
    if not selected_features:  # Verify selected_features is not empty
        raise ValueError(f"selected_features is empty for {method_name}")  # Raise with method context for diagnostics
    # Verify dataset_columns is a valid sequence
    if dataset_columns is None or not isinstance(dataset_columns, (list, tuple)):
        raise ValueError("dataset_columns must be a non-empty list or tuple")  # Raise with type mismatch details
    if not dataset_columns:  # Verify dataset_columns is not empty
        raise ValueError("dataset_columns is empty")  # Raise with empty list details

    mn = (method_name or "").strip().lower()  # Normalize method name for PCA detection
    is_pca = mn == "pca"  # Determine if this is a PCA feature set
    if is_pca:  # If PCA, return component names as-is since they are synthetic
        # Verify all selected are valid PC component names
        if all(isinstance(f, str) and f.strip().upper().startswith("PC") for f in selected_features):
            return list(dict.fromkeys(selected_features))  # Preserve order and remove duplicates for PCA components

    # Build sanitized-to-original column mapping for whitespace-agnostic comparison
    sanitized_col_map = {sanitize_feature_name(col): col for col in dataset_columns}
    valid_features = []  # Accumulate valid features mapped to original dataset column names
    seen_sanitized = set()  # Track sanitized keys already resolved to prevent duplicates
    for f in selected_features:  # Iterate over each selected feature for sanitized lookup
        sf = sanitize_feature_name(f)  # Normalize selected feature name for comparison
        if sf in sanitized_col_map and sf not in seen_sanitized:  # Verify sanitized match exists and not yet resolved
            valid_features.append(sanitized_col_map[sf])  # Append original dataset column name for this feature
            seen_sanitized.add(sf)  # Mark this sanitized key as seen to prevent duplicates

    # Identify features absent even after sanitized comparison
    missing = [f for f in selected_features if sanitize_feature_name(f) not in sanitized_col_map]

    if mn in ("ga", "rfe") and (missing or len(valid_features) != len(selected_features)):
        from utils.selection_evidence import SelectionConflict

        raise SelectionConflict(f"Missing or duplicate {method_name} predictors: {missing or selected_features}")
    if mn == "extra trees":
        if missing or len(valid_features) != len(selected_features):
            raise ValueError(f"Missing or duplicate Extra Trees predictors: {missing or selected_features}")
        if len(sanitized_col_map) != len(dataset_columns):
            keys = Counter(sanitize_feature_name(column) for column in dataset_columns)
            if any(keys[key] != 1 for key in seen_sanitized):
                raise ValueError("Ambiguous Extra Trees predictors in dataset schema")

    if missing and len(valid_features) > 0:  # If partial mismatch detected (some valid, some missing)
        # Print partial-missing warning header
        print(
            f"{BackgroundColors.YELLOW}[WARNING] Missing features detected for"
            f" {BackgroundColors.CYAN}{method_name}{BackgroundColors.YELLOW}:{Style.RESET_ALL}"
        )
        for m in missing:  # Iterate over each missing feature name
            print(f"  - {m}")  # Print individual missing feature name
        # Print valid-features continuation message
        print(
            f"{BackgroundColors.GREEN}Proceeding with"
            f" {BackgroundColors.CYAN}{len(valid_features)}{BackgroundColors.GREEN} valid features for"
            f" {BackgroundColors.CYAN}{method_name}{BackgroundColors.GREEN}.{Style.RESET_ALL}"
        )
        return valid_features  # Return only the valid features mapped to original dataset column names

    if missing and len(valid_features) == 0:  # If all features are missing from dataset columns
        # Print all-missing warning
        print(
            f"{BackgroundColors.RED}[WARNING] All selected features for"
            f" {BackgroundColors.CYAN}{method_name}{BackgroundColors.RED} are missing from dataset"
            f" columns.{Style.RESET_ALL}"
        )
        for m in missing:  # Iterate over each missing feature name
            print(f"  - {m}")  # Print individual missing feature name
        # Print zero-valid fallback message
        print(
            f"{BackgroundColors.YELLOW}Using 0 out of"
            f" {BackgroundColors.CYAN}{len(selected_features)}{BackgroundColors.YELLOW} selected features for"
            f" {BackgroundColors.CYAN}{method_name}{BackgroundColors.YELLOW}.{Style.RESET_ALL}"
        )
        # Raise to signal complete mismatch
        raise ValueError(f"All selected features for {method_name} are missing from dataset columns")

    return list(dict.fromkeys(valid_features))  # Preserve order and remove any residual duplicates from valid features


def get_feature_subset(X_scaled, features, feature_names, *, np):
    """
    Returns a subset of features from the scaled feature set based on the provided feature names.
    Also returns the actual feature names that were successfully selected.

    :param X_scaled: Scaled features (numpy array).
    :param features: List of feature names to select.
    :param feature_names: List of all feature names corresponding to columns in X_scaled.
    :return: Tuple of (subset array, list of actual selected feature names)
    """

    if features:  # Only proceed if the list of selected features is NOT empty/None
        indices = []  # List to store indices of selected features
        selected_names = []  # List to store names of selected features
        # Build one positional lookup table for deterministic column selection
        feature_index_map = {feature_name: idx for idx, feature_name in enumerate(feature_names)}
        for f in features:  # Iterate over each feature in the provided list
            if f in feature_index_map:  # Verify if the feature exists in the full feature list
                indices.append(feature_index_map[f])  # Append the index of the feature
                selected_names.append(f)  # Append the name of the feature
        # Materialize selected columns in C-contiguous order instead of NumPy's column-advanced F-contiguous copy
        subset = np.take(X_scaled, np.asarray(indices, dtype=np.intp), axis=1)
        if not subset.flags.c_contiguous:  # Defensive guard for array subclasses or unusual input layouts
            # Ensure downstream estimators do not create an additional order-conversion copy
            subset = np.ascontiguousarray(subset)
        return subset, selected_names  # Return the subset and actual names
    else:  # If no features are selected (or features is None)
        return np.empty((X_scaled.shape[0], 0)), []  # Return empty array and empty list


def assemble_feature_sets(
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
    *,
    BackgroundColors,
    CONFIG,
    Style,
    apply_pca_transformation,
    assert_predictive_feature_schema,
    get_feature_subset,
    sanitize_feature_name,
    verbose_output,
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

    if config is None:  # If no config provided
        config = CONFIG  # Use global CONFIG

    if feature_sets_config is None:  # If no feature sets config provided
        feature_sets_config = {}  # Use empty dict as fallback

    # Validate source matrix before any feature selection.
    feature_names = assert_predictive_feature_schema(
        feature_names, "assemble_feature_sets source", expected_width=X_train_scaled.shape[1]
    )
    # Retrieve explicit features list (empty list if not set or None)
    explicit_features = feature_sets_config.get("explicit_features", []) or []
    use_full = feature_sets_config.get("use_full", True)  # Toggle for full features strategy (default: enabled)
    use_ga = feature_sets_config.get("use_ga", True)  # Toggle for GA features strategy (default: enabled)
    use_pca = feature_sets_config.get("use_pca", True)  # Toggle for PCA features strategy (default: enabled)
    use_rfe = feature_sets_config.get("use_rfe", True)  # Toggle for RFE features strategy (default: enabled)
    # Toggle for Extra Trees features strategy (default: enabled)
    use_extra_trees = feature_sets_config.get("use_extra_trees", True)

    verbose_output(
        f"{BackgroundColors.GREEN}Feature strategies enabled: Full={use_full}, PCA={use_pca}, RFE={use_rfe},"
        f" GA={use_ga}, ExtraTrees={use_extra_trees}.{Style.RESET_ALL}",
        config=config,
    )  # Log which feature strategies are active for this evaluation

    feature_sets = {}  # Initialize empty feature sets dictionary
    feature_signatures: set[tuple[str, tuple | int]] = (
        set()
    )  # Track semantic feature-set identities to prevent duplicate equivalent runs

    if use_full:  # Include full features set before optional subsets so it remains the baseline
        # Build order-insensitive full-feature identity
        full_signature = ("features", tuple(sorted(sanitize_feature_name(f) for f in feature_names)))
        # Add all features with names as the baseline mode
        feature_sets["Full Features"] = (X_train_scaled, X_test_scaled, feature_names)
        feature_signatures.add(full_signature)  # Register full-feature identity before optional feature modes

    if explicit_features:  # If explicit feature set is provided as an additive strategy
        verbose_output(
            f"{BackgroundColors.GREEN}Explicit feature set enabled with {len(explicit_features)}"
            f" feature(s).{Style.RESET_ALL}",
            config=config,
        )  # Log explicit feature set activation with feature count

        feature_names_list = list(feature_names)  # Normalize feature names to list for safe index lookup
        # Build sanitized-to-original column mapping for whitespace-agnostic comparison
        sanitized_col_map = {sanitize_feature_name(col): col for col in feature_names_list}
        verbose_output(
            f"{BackgroundColors.GREEN}Sanitized column name mapping built with"
            f" {BackgroundColors.CYAN}{len(sanitized_col_map)}{BackgroundColors.GREEN} entries for explicit feature"
            f" comparison.{Style.RESET_ALL}",
            config=config,
        )  # Log sanitized mapping size for diagnostics

        valid_explicit = []  # Accumulate valid explicit features mapped to original dataset column names
        missing_explicit = []  # Accumulate explicit feature names not found in dataset columns
        seen_sanitized = set()  # Track sanitized keys already resolved to prevent duplicates
        for ef in explicit_features:  # Iterate over each requested explicit feature for sanitized lookup
            sef = sanitize_feature_name(ef)  # Normalize explicit feature name for comparison
            # Verify sanitized match exists and not yet resolved
            if sef in sanitized_col_map and sef not in seen_sanitized:
                valid_explicit.append(sanitized_col_map[sef])  # Append original dataset column name for this feature
                seen_sanitized.add(sef)  # Mark sanitized key as seen to prevent duplicates
            elif sef not in sanitized_col_map:  # If no match found even after sanitization
                missing_explicit.append(ef)  # Record original feature name as missing

        if missing_explicit and not valid_explicit:  # If ALL explicit features are absent from dataset columns
            raise ValueError(
                f"Explicit features not found in dataset columns: {missing_explicit}"
            )  # Raise with explicit mismatch details to preserve original error semantics

        if missing_explicit and valid_explicit:  # If PARTIAL mismatch detected (some valid, some missing)
            # Log missing explicit features as warning
            print(
                f"{BackgroundColors.YELLOW}[WARNING] Explicit feature(s) not found in dataset columns and will be"
                f" skipped: {BackgroundColors.CYAN}{missing_explicit}{Style.RESET_ALL}"
            )
            # Log valid features proceeding with original column names
            print(
                f"{BackgroundColors.GREEN}Proceeding with"
                f" {BackgroundColors.CYAN}{len(valid_explicit)}{BackgroundColors.GREEN} valid explicit feature(s):"
                f" {BackgroundColors.CYAN}{valid_explicit}{Style.RESET_ALL}"
            )

        if valid_explicit:  # If at least one explicit feature resolved to a valid original dataset column
            verbose_output(
                f"{BackgroundColors.GREEN}Resolved explicit features to original column names:"
                f" {BackgroundColors.CYAN}{valid_explicit}{Style.RESET_ALL}",
                config=config,
            )  # Log resolved original column names for diagnostics
            # Build order-insensitive feature identity for duplicate prevention
            explicit_signature = ("features", tuple(sorted(sanitize_feature_name(f) for f in valid_explicit)))
            if explicit_signature not in feature_signatures:  # Add explicit mode only when it is semantically distinct
                # Map each resolved original feature name to its column index
                feature_indices = [feature_names_list.index(f) for f in valid_explicit]
                # Extract training columns matching the resolved explicit feature list
                X_train_explicit = X_train_scaled[:, feature_indices]
                # Extract test columns matching the resolved explicit feature list
                X_test_explicit = X_test_scaled[:, feature_indices]
                # Add explicit feature set using original column names as an additional strategy entry
                feature_sets["Explicit Features"] = (X_train_explicit, X_test_explicit, valid_explicit)
                feature_signatures.add(explicit_signature)  # Register explicit feature identity after adding the mode
            else:  # Duplicate explicit feature set
                # Report duplicate feature-set suppression
                print(
                    f"{BackgroundColors.YELLOW}[WARNING] Explicit Features skipped because it is equivalent to an"
                    f" existing feature-set mode.{Style.RESET_ALL}"
                )

    if use_pca:  # Compute PCA transformation only when PCA strategy is enabled
        try:  # Apply PCA transformation while preserving the remaining feature-set modes on failure
            X_train_pca, X_test_pca, _ = apply_pca_transformation(
                X_train_scaled, X_test_scaled, pca_n_components, file, config=config
            )  # Apply PCA transformation if applicable
        except Exception as e:  # Skip PCA mode when transformation fails
            # Report PCA transformation failure
            _exit_if_coordinator_memory_exhaustion()
            print(
                f"{BackgroundColors.YELLOW}[WARNING] PCA Components skipped because transformation failed for"
                f" {BackgroundColors.CYAN}{file}{BackgroundColors.YELLOW}: {e}{Style.RESET_ALL}"
            )
            X_train_pca, X_test_pca = None, None  # Suppress PCA mode after failed transformation
    else:  # PCA strategy is disabled
        X_train_pca, X_test_pca = None, None  # Skip PCA transformation when strategy is disabled

    if use_ga:  # Compute GA subset only when GA strategy is enabled
        # Get GA feature subset for training
        X_train_ga, ga_actual_features = get_feature_subset(X_train_scaled, ga_selected_features, feature_names)
        # Get GA feature subset for testing
        X_test_ga, _ = get_feature_subset(X_test_scaled, ga_selected_features, feature_names)
    else:  # GA strategy is disabled
        # Skip GA subset computation when strategy is disabled
        X_train_ga, X_test_ga, ga_actual_features = None, None, []

    if use_extra_trees:  # Compute Extra Trees subset only when Extra Trees strategy is enabled
        # Get Extra Trees feature subset for training
        X_train_extra_trees, extra_trees_actual_features = get_feature_subset(
            X_train_scaled, extra_trees_selected_features, feature_names
        )
        # Get Extra Trees feature subset for testing
        X_test_extra_trees, _ = get_feature_subset(X_test_scaled, extra_trees_selected_features, feature_names)
    else:  # Extra Trees strategy is disabled
        # Skip Extra Trees subset computation when strategy is disabled
        X_train_extra_trees, X_test_extra_trees, extra_trees_actual_features = None, None, []

    if use_rfe:  # Compute RFE subset only when RFE strategy is enabled
        # Get RFE feature subset for training
        X_train_rfe, rfe_actual_features = get_feature_subset(X_train_scaled, rfe_selected_features, feature_names)
        # Get RFE feature subset for testing
        X_test_rfe, _ = get_feature_subset(X_test_scaled, rfe_selected_features, feature_names)
    else:  # RFE strategy is disabled
        # Skip RFE subset computation when strategy is disabled
        X_train_rfe, X_test_rfe, rfe_actual_features = None, None, []

    # Include GA subset only when the artifact produced at least one usable feature
    if use_ga and X_train_ga is not None and X_train_ga.shape[1] > 0:
        # Build order-insensitive GA feature identity
        ga_signature = ("features", tuple(sorted(sanitize_feature_name(f) for f in ga_actual_features)))
        if ga_signature not in feature_signatures:  # Add GA only when it is semantically distinct
            # GA subset with actual selected names
            feature_sets["GA Features"] = (X_train_ga, X_test_ga, ga_actual_features)
            feature_signatures.add(ga_signature)  # Register GA feature identity
        else:  # Duplicate GA feature set
            # Report duplicate feature-set suppression
            print(
                f"{BackgroundColors.YELLOW}[WARNING] GA Features skipped because it is equivalent to an existing"
                f" feature-set mode.{Style.RESET_ALL}"
            )

    # Include Extra Trees subset only when the artifact produced usable features
    if use_extra_trees and X_train_extra_trees is not None and X_train_extra_trees.shape[1] > 0:
        # Build order-insensitive Extra Trees feature identity
        extra_trees_signature = (
            "features",
            tuple(sorted(sanitize_feature_name(f) for f in extra_trees_actual_features)),
        )
        if extra_trees_signature not in feature_signatures:  # Add Extra Trees only when it is semantically distinct
            # Extra Trees subset with actual selected names
            feature_sets["Extra Trees Features"] = (
                X_train_extra_trees,
                X_test_extra_trees,
                extra_trees_actual_features,
            )
            feature_signatures.add(extra_trees_signature)  # Register Extra Trees feature identity
        else:  # Duplicate Extra Trees feature set
            # Report duplicate feature-set suppression
            print(
                f"{BackgroundColors.YELLOW}[WARNING] Extra Trees Features skipped because it is equivalent to an"
                f" existing feature-set mode.{Style.RESET_ALL}"
            )

    # Include PCA components only when transformation produced both matrices
    if use_pca and X_train_pca is not None and X_test_pca is not None:
        pca_signature = ("pca", int(X_train_pca.shape[1]))  # Build transformed component-space identity
        if pca_signature not in feature_signatures:  # Add PCA only when this component-space identity is distinct
            # PCA components with synthetic names generated later
            feature_sets["PCA Components"] = (X_train_pca, X_test_pca, None)
            feature_signatures.add(pca_signature)  # Register PCA component identity

    # Include RFE subset only when the artifact produced at least one usable feature
    if use_rfe and X_train_rfe is not None and X_train_rfe.shape[1] > 0:
        # Build order-insensitive RFE feature identity
        rfe_signature = ("features", tuple(sorted(sanitize_feature_name(f) for f in rfe_actual_features)))
        if rfe_signature not in feature_signatures:  # Add RFE only when it is semantically distinct
            # RFE subset with actual selected names
            feature_sets["RFE Features"] = (X_train_rfe, X_test_rfe, rfe_actual_features)
            feature_signatures.add(rfe_signature)  # Register RFE feature identity
        else:  # Duplicate RFE feature set
            # Report duplicate feature-set suppression
            print(
                f"{BackgroundColors.YELLOW}[WARNING] RFE Features skipped because it is equivalent to an existing"
                f" feature-set mode.{Style.RESET_ALL}"
            )

    feature_sets = {
        k: v for k, v in feature_sets.items() if v is not None
    }  # Remove any None entries (e.g., PCA if not applied)
    # Keep the required full-feature baseline first, then sort implemented selection modes
    feature_sets = dict(sorted(feature_sets.items(), key=lambda item: (item[0] != "Full Features", item[0])))

    verbose_output(
        f"{BackgroundColors.GREEN}Feature strategy: Assembled {len(feature_sets)} set(s):"
        f" {list(feature_sets.keys())}.{Style.RESET_ALL}",
        config=config,
    )  # Log the final list of assembled feature sets

    return feature_sets  # Return the assembled and sorted feature sets dictionary
