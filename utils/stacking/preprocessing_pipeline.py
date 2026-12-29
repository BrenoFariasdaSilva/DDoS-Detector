"""Preprocessing pipeline implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion


def preprocess_dataframe(
    _owned_df,
    remove_zero_variance=True,
    config=None,
    *,
    _runtime,
):
    """
    Preprocess a DataFrame by removing rows with NaN or infinite values and
    dropping zero-variance numeric features.

    :param df: pandas DataFrame to preprocess
    :param remove_zero_variance: whether to drop numeric columns with zero variance
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: cleaned DataFrame
    """

    df = _owned_df.pop()

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.write_memory_phase_event(
            "before_preprocessing",
            config=config,
            row_count=len(df) if df is not None else None,
            feature_count=len(df.columns) if df is not None else None,
            event_outcome="starting",
        )  # Publish preprocessing start
        if remove_zero_variance:  # If remove_zero_variance is set to True
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Preprocessing DataFrame: {_runtime.BackgroundColors.CYAN}normalizing"
                " and sanitizing column names, removing NaN/infinite rows, and dropping zero-variance numeric"
                f" features{_runtime.BackgroundColors.GREEN}.{_runtime.Style.RESET_ALL}",
                config=config,
            )
        else:  # If remove_zero_variance is set to False
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Preprocessing DataFrame: {_runtime.BackgroundColors.CYAN}normalizing"
                " and sanitizing column names and removing NaN/infinite"
                f" rows{_runtime.BackgroundColors.GREEN}.{_runtime.Style.RESET_ALL}",
                config=config,
            )

        if df is None:  # If the DataFrame is None
            _runtime.write_memory_phase_event(
                "after_preprocessing", config=config, row_count=None, feature_count=None, event_outcome="none_input"
            )  # Publish preprocessing none-input outcome
            return df  # Return None

        from utils.stacking.target_resolution import target_last
        from utils.stacking.selection_validation import training_columns

        if len(df.columns) or config.get("dataset", {}).get("target_column") is not None:
            df = target_last(df, config)
            df.attrs["selection_target"] = df.columns[-1]
        df.attrs.setdefault("selection_size", len(df))
        if "selection_targets" not in df.attrs:
            _runtime.dataset_preprocessing.sanitize_columns(df, _runtime.sanitize_feature_names)
        if not df.columns.is_unique:
            raise ValueError("Classification requires unique column names after sanitization")

        _runtime.dataset_preprocessing.replace_infinities(
            df, infinity=_runtime.np.inf, nan=_runtime.np.nan, inplace=True
        )  # Replace infinite values with NaN in-place to avoid creating a copy
        df_clean = df.dropna()  # Drop rows containing NaN values into a new dataframe
        del df  # Release original dataframe reference to free memory after cleaning
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from deleted original dataframe

        if remove_zero_variance:
            df_clean = training_columns(df_clean, config)

        _runtime.write_memory_phase_event(
            "after_preprocessing",
            config=config,
            row_count=len(df_clean),
            feature_count=len(df_clean.columns),
            event_outcome="completed",
        )  # Publish preprocessing completion
        return df_clean  # Return the cleaned DataFrame
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def scale_and_split(
    _owned_X,
    y,
    test_size=0.2,
    random_state=42,
    config=None,
    row_metadata=None,
    *,
    _runtime,
):
    """
    Scales the numeric features using StandardScaler and splits the data
    into training and testing sets.

    Note: The target encoder is fitted after splitting, using original training labels only.

    :param X: Features DataFrame (must contain numeric features).
    :param y: Target Series or array.
    :param test_size: Fraction of the data to reserve for the test set.
    :param random_state: Seed for the random split for reproducibility.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder) plus metadata partitions when
        row_metadata is supplied
    """

    X = _owned_X.pop()

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Scaling features and splitting data (train/test ratio:"
            f" {_runtime.BackgroundColors.CYAN}{1-test_size}/{test_size}{
                _runtime.BackgroundColors.GREEN
            })...{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        y_series = (
            y if isinstance(y, _runtime.pd.Series) else _runtime.pd.Series(y)
        )  # Normalize target to pandas Series only when needed

        from utils import provenance
        from utils.stacking.split_storage import Predictors, fit_split_scaler

        feature_names = None

        if isinstance(X, Predictors):
            X_values = X
        elif isinstance(X, _runtime.pd.DataFrame):  # If features are a DataFrame
            non_numeric_cols = [
                c for c in X.columns if not _runtime.pd.api.types.is_numeric_dtype(X[c])
            ]  # Detect non-numeric feature columns for warning and filtering
            if non_numeric_cols:  # If non-numeric columns were found
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: Dropping non-numeric feature columns for scaling:"
                    f" {_runtime.BackgroundColors.CYAN}{non_numeric_cols}{_runtime.Style.RESET_ALL}"
                )  # Warn about dropped columns
                numeric_X = X.select_dtypes(include=_runtime.np.number)  # Select only numeric columns when needed
                if numeric_X.empty:  # If no numeric features remain after filtering
                    raise ValueError(
                        f"{_runtime.BackgroundColors.RED}No numeric features found in X after"
                        f" filtering.{_runtime.Style.RESET_ALL}"
                    )  # Raise an error if no numeric features remain
                X_values = numeric_X.to_numpy(copy=False)  # Convert numeric DataFrame to numpy view when possible
                feature_names = numeric_X.columns
                del numeric_X  # Release temporary numeric DataFrame reference to reduce peak memory
            else:  # If all columns are already numeric
                feature_names = X.columns
                X_values = X.to_numpy(
                    copy=False
                )  # Convert directly to numpy view when possible without extra DataFrame filtering copy
        else:  # If features are already array-like
            X_values = _runtime.np.asarray(X)  # Normalize features to numpy array

        del X  # The numeric array owns its backing storage; do not keep the frame alive during fitting.
        if X_values.ndim != 2 or X_values.shape[1] == 0:  # If no usable feature columns are available
            raise ValueError(
                f"{_runtime.BackgroundColors.RED}No numeric features found in X after"
                f" filtering.{_runtime.Style.RESET_ALL}"
            )  # Raise an error if X has no valid feature columns

        _runtime.write_memory_phase_event(
            "before_train_test_split",
            config=config,
            train_sample_count=None,
            test_sample_count=None,
            feature_count=X_values.shape[1],
            event_outcome="starting",
        )  # Publish train/test split start
        random_state = config.get("evaluation", {}).get(
            "random_state", random_state
        )  # Use the active run seed while preserving the function default.
        target_values = y_series.to_numpy(
            copy=False
        )  # Reuse the original target values for stratified splitting before fitting the encoder.
        sample_indices = _runtime.np.arange(
            target_values.shape[0], dtype=_runtime.np.int64
        )  # Build sample index array for index-based stratified splitting
        train_idx, test_idx = _runtime.train_test_split(
            sample_indices, test_size=test_size, random_state=random_state, stratify=target_values
        )  # Split sample indices to avoid DataFrame duplication during train/test partitioning

        from utils.stacking.automl_protocol import check_partition, defer_scaling

        if defer_scaling():
            check_partition(train_idx, test_idx, len(sample_indices))
        if provenance.enabled():
            provenance.record_split(train_idx, test_idx, seed=random_state)
            if feature_names is not None:
                provenance.record_features(feature_names.tolist())

        X_train = X_values[train_idx]  # Materialize training features from index split
        X_test = X_values[test_idx]  # Materialize test features from index split
        le = _runtime.LabelEncoder()  # Initialize the target encoder after isolating the original training rows.
        y_train = _runtime.np.asarray(
            le.fit_transform(target_values[train_idx]), dtype=_runtime.np.int64
        )  # Fit label encoding only on original training labels.
        y_test = _runtime.np.asarray(
            le.transform(target_values[test_idx]), dtype=_runtime.np.int64
        )  # Transform original testing labels without modifying the encoder.
        _runtime.write_memory_phase_event(
            "after_train_test_split",
            config=config,
            train_sample_count=len(y_train),
            test_sample_count=len(y_test),
            feature_count=X_train.shape[1],
            event_outcome="completed",
        )  # Publish train/test split completion

        train_metadata = (
            row_metadata.iloc[train_idx].reset_index(drop=True) if row_metadata is not None else None
        )  # Preserve train row provenance only when requested.
        test_metadata = (
            row_metadata.iloc[test_idx].reset_index(drop=True) if row_metadata is not None else None
        )  # Preserve test row provenance only when requested.
        del (
            sample_indices,
            X_values,
            train_idx,
            test_idx,
        )  # Release split helper arrays and base feature view before augmentation/scaling
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from released split helpers

        _runtime.write_memory_phase_event(
            "before_scaling",
            config=config,
            train_sample_count=len(y_train),
            test_sample_count=len(y_test),
            feature_count=X_train.shape[1],
            event_outcome="starting",
        )  # Publish scaling start
        scaler = _runtime.StandardScaler()  # Initialize the StandardScaler

        from utils.stacking.fold_preprocessing import capture_training

        fit_split_scaler(scaler, X_train)
        if defer_scaling():
            X_train_scaled, X_test_scaled = X_train, X_test
        else:
            capture_training(X_train)
            X_train_scaled = _runtime.np.asarray(scaler.transform(X_train, copy=False))
            X_test_scaled = _runtime.np.asarray(scaler.transform(X_test, copy=False))
        _runtime.write_memory_phase_event(
            "after_scaling",
            config=config,
            train_sample_count=len(y_train),
            test_sample_count=len(y_test),
            feature_count=X_train_scaled.shape[1],
            event_outcome="completed",
        )  # Publish scaling completion

        del X_train, X_test, y_series  # Release large pre-scaled matrices and temporary target Series after scaling
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from released pre-scaled matrices

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Data split successful. Training set shape:"
            f" {_runtime.BackgroundColors.CYAN}{X_train_scaled.shape}{_runtime.BackgroundColors.GREEN}. Testing set"
            f" shape: {_runtime.BackgroundColors.CYAN}{X_test_scaled.shape}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the successful split message

        split_result = (
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test,
            scaler,
            le,
        )  # Return scaled features, targets, and fitted preprocessing.
        if row_metadata is not None:
            return split_result + (
                train_metadata,
                test_metadata,
            )  # Return aligned provenance for verified LSTM windows.
        return split_result  # Return the original six-value contract.
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def prepare_evaluation_data_splits(
    _owned_df,
    config=None,
    include_lstm_metadata=False,
    lstm_source_file='single_file',
    *,
    _runtime,
):
    """
    Prepare original-only training and testing data splits.

    :param df: DataFrame with the original dataset
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple of (X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder) plus metadata partitions
        when requested, or None if single-class target
    """

    df = _owned_df.pop()

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        from utils.stacking.target_resolution import target_last

        df = target_last(df, config)
        row_metadata = (
            _runtime.extract_lstm_row_metadata(df, lstm_source_file) if include_lstm_metadata else None
        )  # Capture row provenance before feature-only views are built.
        numeric_columns = [
            column
            for column in df.iloc[:0, :-1].select_dtypes(include=_runtime.np.number).columns
            if not _runtime.is_lstm_metadata_column(column)
        ]
        from utils.stacking.split_storage import Predictors, predictors

        X_full = predictors(df, numeric_columns, config)
        y = df.iloc[:, -1]  # Extract target column as the last column
        del df  # Drop the original mixed-type frame before allocating split matrices.
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from released feature view references

        if len(_runtime.np.unique(y)) < 2:  # Verify if there is more than one class
            print(
                f"{_runtime.BackgroundColors.RED}Target column has only one class. Cannot perform classification."
                f" Skipping.{_runtime.Style.RESET_ALL}"
            )  # Output the error message
            return None  # Return None to signal classification is not possible

        if isinstance(X_full, Predictors):
            # The chunked gather object retains only vectors, never column names.
            from utils import provenance

            if provenance.enabled():
                provenance.record_features(numeric_columns)

        feature_input = [X_full]
        del X_full
        split_result = _runtime.scale_and_split(
            feature_input.pop(), y, config=config, row_metadata=row_metadata
        )  # Transfer the numeric input so scaling can release it.

        del y  # Release original split inputs after scale_and_split returns
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from released original split inputs

        return split_result  # Return the prepared original-only data splits and preprocessing.
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def apply_pca_transformation(
    X_train_scaled,
    X_test_scaled,
    pca_n_components,
    file_path=None,
    config=None,
    feature_names=None,
    scaler=None,
    source_files=None,
    cache_context=None,
    fit_row_count=None,
    *,
    _runtime,
):
    """
    Applies Principal Component Analysis (PCA) transformation to the scaled training
    and testing datasets using the optimal number of components.

    First attempts to load a pre-fitted PCA object from disk. If not found,
    fits a new PCA model on the training data.

    :param X_train_scaled: Scaled training features (numpy array).
    :param X_test_scaled: Scaled testing features (numpy array).
    :param pca_n_components: Optimal number of components (integer), or None/0 if PCA is skipped.
    :param file_path: Path to the dataset CSV file (optional, for loading pre-fitted PCA).
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param feature_names: Ordered numeric feature names supplied to the scaled matrices.
    :param scaler: Fitted scaler that produced the scaled matrices.
    :param source_files: Ordered source files used to construct the evaluated data.
    :param cache_context: Split and experiment identity metadata for compatibility validation.
    :param fit_row_count: Number of leading original training rows used to fit PCA, or None to fit on every training
        row.
    :return: Tuple (X_train_pca, X_test_pca, pca) - Transformed features and fitted transformer, or null values.
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        X_train_pca = None  # Initialize PCA training features
        X_test_pca = None  # Initialize PCA testing features
        pca = None  # Initialize the fitted PCA transformer returned for classifier persistence.

        if pca_n_components is not None and pca_n_components > 0:  # If PCA components are specified
            train_rows = int(X_train_scaled.shape[0])  # Count every training row transformed by PCA.
            fit_rows = (
                train_rows if fit_row_count is None else int(fit_row_count)
            )  # Resolve the leading original rows that define the PCA fit.
            if not 0 < fit_rows <= train_rows:  # Require a non-empty fit population inside the training matrix.
                raise ValueError(
                    f"PCA fit row count {fit_rows} must be within 1 and {train_rows}"
                )  # Refuse an ambiguous PCA fitting population.
            X_fit_scaled = (
                X_train_scaled[:fit_rows] if fit_rows < train_rows else X_train_scaled
            )  # Fit only on original rows when appended synthetic rows are present.
            n_features = X_train_scaled.shape[1]  # Get the number of features in the training set
            n_components = min(
                pca_n_components, n_features
            )  # Effective number of components cannot exceed number of features

            if n_components < pca_n_components:  # Verify if the component count was reduced
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: Reduced PCA components from {pca_n_components} to"
                    f" {n_components} due to limited features ({n_features}).{_runtime.Style.RESET_ALL}"
                )

            dataset_reference = (
                str(file_path) if file_path else "unspecified dataset"
            )  # Resolve the dataset identity shown in stage logs and Telegram.
            dataset_scope = (
                "combined dataset"
                if file_path and _runtime.resolve_path_represents_directory(str(file_path))
                else "dataset"
            )  # Describe directory-backed evaluation accurately.
            resolved_source_files = (
                list(source_files)
                if source_files is not None
                else (
                    [str(file_path)]
                    if file_path and not _runtime.resolve_path_represents_directory(str(file_path))
                    else []
                )
            )  # Use exact caller provenance or the single evaluated dataset file.
            pca_cache_context = None  # Initialize cache provenance as unavailable until every required field is built.
            pca_artifact_paths = None  # Initialize artifact paths as unavailable until cache identity succeeds.
            try:  # Disable cache reuse safely when complete provenance cannot be built.
                pca_cache_context = _runtime.build_stacking_pca_cache_context(
                    str(file_path),
                    resolved_source_files,
                    list(feature_names or []),
                    X_fit_scaled,
                    X_test_scaled,
                    scaler,
                    n_components,
                    dict(cache_context or {}),
                    config=config,
                )  # Build strict dataset, split, scaling, and PCA compatibility provenance.
                pca_artifact_paths = _runtime.resolve_stacking_pca_artifact_paths(
                    str(file_path), pca_cache_context, config
                )  # Resolve artifacts under the existing dataset-specific Stacking model directory.
            except Exception as exc:  # Continue with a fresh in-memory fit when provenance is incomplete.
                _exit_if_coordinator_memory_exhaustion()
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Fitted PCA cache reuse is unavailable because"
                    f" provenance could not be built: {exc}{_runtime.Style.RESET_ALL}"
                )  # Report why safe cache reuse is disabled.

            metadata_path_text = (
                str(pca_artifact_paths["metadata_path"]) if pca_artifact_paths is not None else "unavailable"
            )  # Resolve metadata path text for stage logging.
            transformer_path_text = (
                str(pca_artifact_paths["transformer_path"]) if pca_artifact_paths is not None else "unavailable"
            )  # Resolve transformer path text for stage logging.
            (
                requested_feature_extraction_n_jobs,
                effective_feature_extraction_n_jobs,
                feature_extraction_adjustment_reason,
            ) = _runtime.resolve_feature_extraction_n_jobs(
                config=config
            )  # Resolve independent requested and RAM-safe PCA thread counts.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Starting PCA feature extraction for {dataset_scope} using"
                f" {_runtime.BackgroundColors.CYAN}{n_components}{_runtime.BackgroundColors.GREEN} components."
                " PCA_Results.csv selected:"
                f" {_runtime.BackgroundColors.CYAN}{pca_n_components}{_runtime.BackgroundColors.GREEN}. Dataset:"
                f" {_runtime.BackgroundColors.CYAN}{dataset_reference}{_runtime.Style.RESET_ALL}"
            )  # Announce the selected and effective component counts before transformation.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Feature extraction n_jobs requested:"
                f" {_runtime.BackgroundColors.CYAN}{requested_feature_extraction_n_jobs}{_runtime.Style.RESET_ALL}"
            )  # Report the user-controlled feature extraction request.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Feature extraction n_jobs effective:"
                f" {_runtime.BackgroundColors.CYAN}{effective_feature_extraction_n_jobs}{_runtime.Style.RESET_ALL}"
            )  # Report the effective thread limit used for PCA numerical work.
            if (
                feature_extraction_adjustment_reason is not None
            ):  # Report any CPU or RAM safety reduction once at the PCA stage.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Feature extraction n_jobs reduced from"
                    f" {_runtime.BackgroundColors.CYAN}{requested_feature_extraction_n_jobs}{
                        _runtime.BackgroundColors.YELLOW
                    }"
                    f" to {_runtime.BackgroundColors.CYAN}{effective_feature_extraction_n_jobs}{
                        _runtime.BackgroundColors.YELLOW
                    }"
                    f" because {feature_extraction_adjustment_reason}.{_runtime.Style.RESET_ALL}"
                )  # Explain why the effective feature extraction value differs.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Applying feature extraction thread limit during PCA"
                " fit/transform:"
                f" {_runtime.BackgroundColors.CYAN}{effective_feature_extraction_n_jobs}{_runtime.Style.RESET_ALL}"
            )  # Announce the narrowly scoped numerical thread limit.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Expected fitted PCA cache metadata:"
                f" {_runtime.BackgroundColors.CYAN}{metadata_path_text}{_runtime.Style.RESET_ALL}"
            )  # Report the companion provenance path before lookup.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Expected fitted PCA transformer:"
                f" {_runtime.BackgroundColors.CYAN}{transformer_path_text}{_runtime.Style.RESET_ALL}"
            )  # Report the joblib transformer path before lookup.
            telegram_adjustment_text = (
                f"\nAdjustment reason: {feature_extraction_adjustment_reason}."
                if feature_extraction_adjustment_reason is not None
                else ""
            )  # Format an optional RAM or CPU adjustment line without adding another Telegram message.
            _runtime.send_telegram_message(
                _runtime.TELEGRAM_BOT,
                f"PCA feature extraction/transformation started for {dataset_scope}.\nComponents selected from"
                f" PCA_Results.csv: {pca_n_components}.\nComponents used: {n_components}.\nRequested feature extraction"
                f" jobs: {requested_feature_extraction_n_jobs}.\nEffective feature extraction jobs:"
                f" {effective_feature_extraction_n_jobs}.{telegram_adjustment_text}\nDataset:"
                f" {dataset_reference}\nFitted PCA metadata will be attempted at: {metadata_path_text}\nA compatible"
                " fitted transformer will be reused before fitting when provenance matches.",
            )  # Send one stage-level PCA notification through the existing Telegram path.

            from utils.stacking.pca_replay import ColdProjection

            projection = ColdProjection(pca_cache_context)
            pca = (
                _runtime.load_stacking_pca_cache(pca_cache_context, pca_artifact_paths, config=config)
                if not projection.retry and pca_cache_context is not None and pca_artifact_paths is not None
                else None
            )  # Load only a strictly compatible provenance-bearing fitted transformer.
            if pca is None:  # A retried cold group must reproduce fit_transform after publishing the transformer.
                cold = True
                print(
                    f"{_runtime.BackgroundColors.GREEN}[INFO] Compatible fitted PCA transformer cache was not loaded."
                    " Fitting PCA and transforming the training matrix now using"
                    f" {_runtime.BackgroundColors.CYAN}{n_components}{_runtime.BackgroundColors.GREEN}"
                    f" components.{_runtime.Style.RESET_ALL}"
                )  # State why computation begins after cache lookup.
                pca = _runtime.hpo_compatible_pca(
                    n_components, config
                )  # Initialize PCA with the effective number of components.
                with _runtime.threadpool_limits(
                    limits=effective_feature_extraction_n_jobs
                ):  # Limit only PCA BLAS and OpenMP work without changing process-global defaults permanently.
                    X_train_pca = projection.fit_transform(
                        pca, X_fit_scaled
                    )  # Fit exact PCA on original training rows only and transform those rows.
                    if (
                        fit_rows < train_rows
                    ):  # Project appended synthetic training rows with the same original-fitted PCA.
                        X_train_pca = _runtime.np.concatenate(
                            (X_train_pca, pca.transform(X_train_scaled[fit_rows:])), axis=0
                        )  # Preserve original-then-synthetic training row order.
                if (
                    not projection.retry and pca_cache_context is not None and pca_artifact_paths is not None
                ):  # Persist only when complete provenance and safe dataset-local paths exist.
                    print(
                        f"{_runtime.BackgroundColors.GREEN}[INFO] Saving provenance-bearing fitted PCA transformer"
                        " under:"
                        f" {_runtime.BackgroundColors.CYAN}{pca_artifact_paths['models_directory']}{
                            _runtime.Style.RESET_ALL
                        }"
                    )  # Announce the existing Stacking model artifact directory.
                    _runtime.save_stacking_pca_cache(
                        pca, pca_cache_context, pca_artifact_paths, config=config
                    )  # Atomically save transformer and companion metadata without changing evaluation semantics.
            else:  # Reuse the validated fitted transformer without fitting again.
                cold = False
                with _runtime.threadpool_limits(
                    limits=effective_feature_extraction_n_jobs
                ):  # Limit only cached PCA training transformation numerical work.
                    X_train_pca = pca.transform(
                        X_train_scaled
                    )  # Transform the current training matrix using the compatible cached fitted PCA.

            with _runtime.threadpool_limits(
                limits=effective_feature_extraction_n_jobs
            ):  # Limit only PCA testing transformation numerical work.
                X_test_pca = pca.transform(X_test_scaled)  # Transform the testing data with the same fitted PCA state.
            if cold:
                projection.verify(pca, X_train_pca, X_test_pca)

            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] PCA feature extraction completed. Transformed training data"
                f" shape: {_runtime.BackgroundColors.CYAN}{X_train_pca.shape}{_runtime.BackgroundColors.GREEN}."
                " Transformed test data shape:"
                f" {_runtime.BackgroundColors.CYAN}{X_test_pca.shape}{_runtime.Style.RESET_ALL}"
            )  # Report both dense transformed matrix shapes before model evaluation.

        return X_train_pca, X_test_pca, pca  # Return transformed features and the fitted preprocessing transformer.
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
