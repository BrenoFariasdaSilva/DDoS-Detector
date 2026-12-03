"""Legacy HPO CSV cache and trial persistence.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""


def get_cache_file_path(csv_path, *, _runtime):
    """
    Generate cache file path for a specific dataset.

    :param csv_path: Path to the CSV dataset file.
    :return: Absolute path to the cache CSV file.
    """

    try:
        file_dir = _runtime.os.path.dirname(csv_path)  # Directory containing the dataset file
        cache_filename = f"{_runtime.CACHE_PREFIX}{_runtime.RESULTS_FILENAME}"  # Cache filename with prefix
        cache_dir = _runtime.os.path.join(file_dir, "Classifiers_Hyperparameters")  # Cache directory
        cache_file = _runtime.os.path.join(cache_dir, cache_filename)  # Full cache path

        return cache_file  # Return cache file path
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def get_results_file_path(csv_path, *, _runtime):
    """
    Generate results file path for a specific dataset.

    :param csv_path: Path to the CSV dataset file
    :return: Absolute path to the results CSV file
    """

    try:
        file_dir = _runtime.os.path.dirname(csv_path)  # Directory containing the dataset file
        results_dir = _runtime.os.path.join(file_dir, "Classifiers_Hyperparameters")  # Results directory
        results_file = _runtime.os.path.join(results_dir, _runtime.RESULTS_FILENAME)  # Full results path

        return results_file  # Return results file path
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def load_cache_results(csv_path, *, _runtime):
    """
    Load cached optimization results from CSV file.

    :param csv_path: Path to the CSV dataset file being processed
    :return: Dictionary mapping (model_name, params_json) to result dict
    """

    try:
        cache_file = _runtime.get_cache_file_path(csv_path)  # Get cache file path

        if not _runtime.verify_filepath_exists(cache_file):  # If cache file doesn't exist
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}No cache file found at:"
                f" {_runtime.BackgroundColors.CYAN}{cache_file}{_runtime.Style.RESET_ALL}"
            )
            return {}  # Return empty dict

        try:  # Try to load cache
            cache_df = _runtime.pd.read_csv(cache_file)  # Load cache CSV
            cache_df.columns = cache_df.columns.str.strip()  # Remove leading/trailing whitespace from column names
            cache_dict = {}  # Dictionary to store cache

            for _, row in cache_df.iterrows():  # Iterate over cached rows
                model_name = row.get("model")  # Get model name
                params_json = row.get("params")  # Get params as JSON string (FIXED: was "best_params")

                if model_name and params_json:  # If both are present
                    key = (model_name, params_json)  # Create composite key
                    cache_dict[key] = row.to_dict()  # Store entire row as dict

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Loaded"
                f" {_runtime.BackgroundColors.CYAN}{len(cache_dict)}{_runtime.BackgroundColors.GREEN} cached results"
                f" from: {_runtime.BackgroundColors.CYAN}{cache_file}{_runtime.Style.RESET_ALL}"
            )
            return cache_dict  # Return cached results

        except Exception as e:  # If loading fails
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Failed to load cache file: {e}{_runtime.Style.RESET_ALL}"
            )
            return {}  # Return empty dict
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def is_fully_processed(csv_path, models, *, _runtime):
    """
    Verify if the dataset has already been fully processed in the results file.

    :param csv_path: Path to the CSV dataset file.
    :param models: Dictionary of models being processed.
    :return: True if all models have been processed, False otherwise.
    """

    try:
        results_file = _runtime.get_results_file_path(csv_path)  # Get results file path
        base_filename = _runtime.os.path.basename(csv_path)  # Get base filename

        if not _runtime.verify_filepath_exists(results_file):  # If results file doesn't exist
            return False  # Not fully processed

        try:  # Try to verify results file
            results_df = _runtime.pd.read_csv(results_file)  # Load results CSV

            file_results = results_df[results_df["base_csv"] == base_filename]  # Filter by filename

            if file_results.empty:  # If no results for this file
                return False  # Not processed

            processed_models = set(
                _runtime.cast(_runtime.pd.Series, file_results["model"]).unique()
            )  # Get processed models
            required_models = set(models.keys())  # Get required models

            if required_models.issubset(processed_models):  # If all models processed
                print(
                    f"{_runtime.BackgroundColors.GREEN}File"
                    f" {_runtime.BackgroundColors.CYAN}{base_filename}{_runtime.BackgroundColors.GREEN} already fully"
                    f" processed. Skipping.{_runtime.Style.RESET_ALL}"
                )
                return True  # Fully processed

            return False  # Not fully processed

        except Exception as e:  # If checking fails
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Failed to verify results file:"
                f" {e}{_runtime.Style.RESET_ALL}"
            )
            return False  # Assume not processed
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def save_to_cache(csv_path, result_entry, *, _runtime):
    """
    Append a single result entry to the cache CSV file.

    :param csv_path: Path to the CSV dataset file
    :param result_entry: OrderedDict containing the result to cache
    :return: None
    """

    try:
        cache_file = _runtime.get_cache_file_path(csv_path)  # Get cache file path
        cache_dir = _runtime.os.path.dirname(cache_file)  # Get cache directory

        _runtime.os.makedirs(cache_dir, exist_ok=True)  # Ensure cache directory exists

        try:  # Try to save to cache
            save_entry = dict(result_entry)  # Create a copy of the entry to modify
            for k, v in list(save_entry.items()):  # Iterate over key-value pairs
                if v is None:  # Skip None values
                    continue  # Continue to next item
                key_l = k.lower()  # Lowercase key for verification
                if (
                    "time" in key_l or "execution" in key_l or k in ("params", "hyperparameters", "hardware")
                ):  # Skip time/execution/hardware/params fields
                    continue  # Continue to next item
                if any(
                    m in key_l for m in ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "auc", "roc")
                ):  # Verify if key holds a classification metric that must preserve full precision
                    continue  # Preserve full-precision classification metric without truncation

            result_df = _runtime.pd.DataFrame([save_entry])  # Create DataFrame from entry

            if _runtime.verify_filepath_exists(cache_file):  # If cache file exists
                result_df.to_csv(cache_file, mode="a", header=False, index=False)  # Append without header
            else:  # If cache file doesn't exist
                result_df.to_csv(cache_file, mode="w", header=True, index=False)  # Write with header

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Saved result to cache:"
                f" {_runtime.BackgroundColors.CYAN}{cache_file}{_runtime.Style.RESET_ALL}"
            )

        except Exception as e:  # If saving fails
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Failed to save to cache: {e}{_runtime.Style.RESET_ALL}"
            )
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def remove_cache_file(csv_path, *, _runtime):
    """
    Remove the cache file after successful completion.

    :param csv_path: Path to the CSV dataset file
    :return: None
    """

    try:
        cache_file = _runtime.get_cache_file_path(csv_path)  # Get cache file path

        if _runtime.verify_filepath_exists(cache_file):  # If cache file exists
            try:  # Try to remove cache file
                _runtime.os.remove(cache_file)  # Delete cache file
                print(
                    f"{_runtime.BackgroundColors.GREEN}Removed cache file:"
                    f" {_runtime.BackgroundColors.CYAN}{cache_file}{_runtime.Style.RESET_ALL}"
                )
            except Exception as e:  # If removal fails
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: Failed to remove cache file:"
                    f" {e}{_runtime.Style.RESET_ALL}"
                )
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def get_partial_trial_cache_path(csv_path, *, _runtime):
    """
    Generate the per-trial partial cache file path for a specific dataset.

    :param csv_path: Path to the CSV dataset file.
    :return: Absolute path to the per-trial partial cache CSV file.
    """

    try:
        file_dir = _runtime.os.path.dirname(csv_path)  # Directory containing the dataset file
        dataset_stem = _runtime.os.path.splitext(_runtime.os.path.basename(csv_path))[
            0
        ]  # Dataset filename without extension
        cache_filename = (  # Partial trial cache filename built from prefix and dataset stem
            f"{_runtime.PARTIAL_TRIAL_CACHE_PREFIX}{dataset_stem}.csv"
        )
        cache_dir = _runtime.os.path.join(
            file_dir, "Classifiers_Hyperparameters"
        )  # Shared cache directory alongside the main results
        return _runtime.os.path.join(cache_dir, cache_filename)  # Return the full partial trial cache file path
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def compute_trial_hash(classifier_name, params_json, dataset_name, file_name, feature_set, *, _runtime):
    """
    Compute a deterministic SHA-256 hash for a hyperparameter trial.

    :param classifier_name: Name of the classifier model for this trial.
    :param params_json: JSON string of hyperparameter values with sorted keys.
    :param dataset_name: Config-level dataset name key for identification.
    :param file_name: Base filename of the dataset CSV being processed.
    :param feature_set: Feature selection strategy label used in this trial.
    :return: Deterministic 16-character hexadecimal hash string for this trial.
    """

    try:
        raw = (  # Concatenate all identity fields with a pipe separator to ensure global uniqueness
            f"{classifier_name}|{params_json}|{dataset_name}|{file_name}|{feature_set}"
        )
        return _runtime.hashlib.sha256(raw.encode("utf-8")).hexdigest()[
            :16
        ]  # Return the first 16 hex characters of the SHA-256 digest as the trial hash
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def load_partial_trial_cache(csv_path, *, _runtime):
    """
    Load the per-trial partial cache for a dataset into a lookup dictionary.

    :param csv_path: Path to the CSV dataset file being processed.
    :return: Dictionary keyed by (dataset_name, file_name, classifier_name, feature_set, params_json) tuples mapping to cached row dicts.
    """

    try:
        cache_path = _runtime.get_partial_trial_cache_path(
            csv_path
        )  # Resolve the partial trial cache file path for this dataset
        if not _runtime.verify_filepath_exists(cache_path):  # Return empty lookup when no partial cache file exists yet
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}[DEBUG] No partial trial cache found at:"
                f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
            )  # Log absence of the partial cache file
            return {}  # Return empty dict indicating no prior trial results were persisted

        try:  # Attempt to load and parse the partial trial cache CSV
            cache_df = _runtime.pd.read_csv(cache_path)  # Load the partial trial cache CSV into a DataFrame
            cache_df.columns = cache_df.columns.str.strip()  # Remove leading/trailing whitespace from all column names
            lookup = {}  # Initialize the lookup dictionary for O(1) resume queries
            for _, row in cache_df.iterrows():  # Iterate over each persisted trial row to populate the lookup
                key = (
                    str(row.get("dataset_name", "")),  # Dataset name component of the composite lookup key
                    str(row.get("file_name", "")),  # File name component of the composite lookup key
                    str(row.get("classifier_name", "")),  # Classifier name component of the composite lookup key
                    str(row.get("feature_set", "")),  # Feature set component of the composite lookup key
                    str(row.get("params", "")),  # Serialized params component of the composite lookup key
                )  # Five-field composite tuple matching the key structure used in filter_combinations_by_partial_cache
                lookup[key] = row.to_dict()  # Map the composite key to the full cached row dict for metric retrieval

            print(
                f"{_runtime.BackgroundColors.GREEN}[DEBUG] Loaded partial cache with"
                f" {_runtime.BackgroundColors.CYAN}{len(lookup)}{_runtime.BackgroundColors.GREEN} entries from:"
                f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
            )  # Log the number of loaded partial cache entries
            return lookup  # Return the populated lookup dictionary to the caller

        except Exception as load_err:  # Handle corrupted or malformed partial cache files gracefully without aborting
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Partial trial cache corrupted or unreadable at"
                f" {cache_path}: {load_err}. Continuing without resume.{_runtime.Style.RESET_ALL}"
            )  # Warn about corruption and announce safe continuation
            return {}  # Return empty dict to allow full re-evaluation without crashing
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def build_partial_trial_row(
    csv_path,
    model_name,
    current_params,
    metrics,
    elapsed,
    dataset_name_cfg,
    feature_set,
    n_samples_train,
    n_samples_test,
    n_features,
    *,
    _runtime,
):
    """
    Build an OrderedDict row for a single trial to persist in the per-trial partial cache.

    :param csv_path: Path to the CSV dataset file being processed.
    :param model_name: Name of the classifier model being evaluated.
    :param current_params: Dictionary of hyperparameter names and values for this trial.
    :param metrics: Dictionary of evaluation metrics, or None if evaluation failed.
    :param elapsed: Elapsed wall-clock time in seconds for this trial.
    :param dataset_name_cfg: Config-level dataset name key for identification.
    :param feature_set: Feature selection strategy label used in this trial.
    :param n_samples_train: Number of training samples used in this trial.
    :param n_samples_test: Number of test samples available for this trial.
    :param n_features: Number of features used in this trial.
    :return: OrderedDict with all required trial fields for per-trial partial cache persistence.
    """

    try:
        params_json = _runtime.json.dumps(
            current_params, sort_keys=True
        )  # Serialize params with sorted keys for deterministic composite key matching
        file_name = _runtime.os.path.basename(csv_path)  # Extract the base filename from the dataset path
        dataset_path = _runtime.os.path.dirname(csv_path)  # Extract the dataset directory from the dataset path
        trial_hash = _runtime.compute_trial_hash(
            model_name, params_json, dataset_name_cfg, file_name, feature_set
        )  # Compute deterministic hash for deduplication and resume matching
        now = _runtime.datetime.datetime.now()  # Capture the current timestamp for trial metadata fields
        row = _runtime.OrderedDict(
            [  # Build the ordered trial row with all required identification, model, config, metric, and timestamp fields
                ("dataset_name", dataset_name_cfg),  # Config-level dataset name for identification
                ("dataset_path", dataset_path),  # Dataset directory path for context
                ("file_name", file_name),  # Base CSV filename for composite key matching
                ("base_csv", file_name),  # Alias matching the main results schema column name
                ("execution_mode", "separate_files"),  # Execution mode is always separate_files for this script
                ("attack_types_combined", None),  # Not applicable for separate_files execution mode
                ("classifier_name", model_name),  # Classifier name for identification and lookup
                ("classifier_type", model_name),  # Classifier type matching classifier_name
                ("model_name", model_name),  # Model name for identification
                ("params", params_json),  # Serialized hyperparameter combination with sorted keys
                ("feature_set", feature_set),  # Feature selection strategy label for composite key matching
                ("feature_selection_enabled", True),  # Feature selection is always enabled in this pipeline
                ("hyperparameters_enabled", True),  # Hyperparameter optimization is always enabled in this pipeline
                ("data_augmentation_enabled", False),  # Data augmentation is not applicable for this script
                ("cv_method", "StratifiedKFold"),  # Cross-validation method used for all evaluations in this script
                ("train_test_split_ratio", "80/20"),  # Train/test split ratio used during dataset preparation
                ("n_features", n_features),  # Number of features used for this trial
                ("n_samples_train", n_samples_train),  # Number of training samples used for this trial
                ("n_samples_test", n_samples_test),  # Number of test samples available for this trial
                (
                    "accuracy",
                    metrics.get("accuracy") if metrics else None,
                ),  # Accuracy metric value or None on evaluation failure
                (
                    "precision",
                    metrics.get("precision") if metrics else None,
                ),  # Precision metric value or None on evaluation failure
                (
                    "recall",
                    metrics.get("recall") if metrics else None,
                ),  # Recall metric value or None on evaluation failure
                (
                    "f1_score",
                    metrics.get("f1_score") if metrics else None,
                ),  # F1 score metric value or None on evaluation failure
                (
                    "fpr",
                    metrics.get("false_positive_rate") if metrics else None,
                ),  # False positive rate or None on evaluation failure
                (
                    "fnr",
                    metrics.get("false_negative_rate") if metrics else None,
                ),  # False negative rate or None on evaluation failure
                ("elapsed_time_s", int(round(float(elapsed or 0.0)))),  # Elapsed time rounded to the nearest second
                ("timestamp_full", now.strftime("%Y-%m-%d %H:%M:%S")),  # Full ISO-format timestamp of trial completion
                ("timestamp_date", now.strftime("%Y-%m-%d")),  # Date component of the trial completion timestamp
                ("timestamp_time", now.strftime("%H:%M:%S")),  # Time component of the trial completion timestamp
                ("trial_hash", trial_hash),  # Deterministic hash for deduplication and exact resume matching
            ]
        )  # Return the fully assembled trial row OrderedDict
        return row  # Return assembled trial row to the caller
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def persist_partial_trial_result(csv_path, row_dict, *, metrics, _runtime):
    """
    Append a single trial result row to the per-trial partial cache file.

    :param csv_path: Path to the CSV dataset file being processed.
    :param row_dict: OrderedDict containing the trial row fields to persist.
    :return: None.
    """

    try:
        cache_path = _runtime.get_partial_trial_cache_path(csv_path)  # Resolve the target partial trial cache file path
        cache_dir = _runtime.os.path.dirname(cache_path)  # Extract the cache directory from the resolved path
        try:  # Guard all file operations against I/O errors to prevent pipeline interruption on write failure
            _runtime.os.makedirs(
                cache_dir, exist_ok=True
            )  # Ensure the cache directory exists before attempting to write
            row_df = _runtime.pd.DataFrame([row_dict])  # Wrap the row dict in a single-row DataFrame for CSV export
            if _runtime.verify_filepath_exists(cache_path):  # Verify if the partial trial cache file already exists
                row_df.to_csv(
                    cache_path, mode="a", header=False, index=False
                )  # Append row without header to preserve all existing trial rows
            else:  # Create a new partial trial cache file with header when none exists
                row_df.to_csv(
                    cache_path, mode="w", header=True, index=False
                )  # Write header and first trial row to the new partial cache file
            _runtime.publish_trial_observation(cache_path, row_dict, metrics)
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}[DEBUG] Persisted trial result to partial cache:"
                f" {_runtime.BackgroundColors.CYAN}{cache_path}{_runtime.Style.RESET_ALL}"
            )  # Log persistence confirmation when verbose is active
        except Exception as write_err:  # Handle write failures without aborting the pipeline execution
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to persist trial to partial cache:"
                f" {write_err}{_runtime.Style.RESET_ALL}"
            )  # Warn about persistence failure without propagating the exception
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def filter_combinations_by_partial_cache(
    combinations_to_test, keys, model_name, csv_path, dataset_name_cfg, feature_set, partial_cache_lookup, *, _runtime
):
    """
    Filter hyperparameter combinations already present in the per-trial partial cache.

    :param combinations_to_test: List of hyperparameter value tuples to evaluate.
    :param keys: List of hyperparameter parameter names corresponding to combination values.
    :param model_name: Name of the classifier model being evaluated.
    :param csv_path: Path to the CSV dataset file being processed.
    :param dataset_name_cfg: Config-level dataset name key for composite key matching.
    :param feature_set: Feature selection strategy label for composite key matching.
    :param partial_cache_lookup: Dictionary keyed by composite tuples from load_partial_trial_cache.
    :return: Tuple (filtered_combinations, skipped_count) with uncached combinations and the skip count.
    """

    try:
        if not partial_cache_lookup:  # Return all combinations unchanged when the partial trial cache is empty
            return combinations_to_test, 0  # No filtering to apply when no cached entries exist

        file_name = _runtime.os.path.basename(
            csv_path
        )  # Extract base filename from the dataset path for lookup key construction
        filtered = []  # Accumulate combinations not found in the partial trial cache for evaluation
        skipped = 0  # Count combinations skipped due to a partial trial cache hit

        for combo in combinations_to_test:  # Iterate each combination to test against the partial trial cache
            params_dict = dict(
                zip(keys, combo)
            )  # Build hyperparameter dict from parameter names and combination values
            params_json = _runtime.json.dumps(
                params_dict, sort_keys=True
            )  # Serialize params with sorted keys for deterministic lookup matching
            lookup_key = (
                dataset_name_cfg,
                file_name,
                model_name,
                feature_set,
                params_json,
            )  # Build composite key matching the five-field structure stored by build_partial_trial_row

            if (
                lookup_key in partial_cache_lookup
            ):  # Verify if this combination was already evaluated and persisted in the partial cache
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.GREEN}[DEBUG] Skipping cached combination for"
                    f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.BackgroundColors.GREEN}:"
                    f" {_runtime.BackgroundColors.CYAN}{params_json}{_runtime.Style.RESET_ALL}"
                )  # Log the skipped combination for traceability when verbose is active
                skipped += 1  # Increment the skip counter for this model
            else:  # Combination not found in the partial cache; schedule it for evaluation
                filtered.append(combo)  # Add the uncached combination to the evaluation list

        return filtered, skipped  # Return the filtered combination list and the total skip count to the caller
    except Exception as e:
        print(str(e))
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)
        raise


def migrate_results_csv_schema(filepath, *, _runtime):
    """
    Migrates an existing results CSV from the old schema to the new schema.

    :param filepath: Absolute or relative path to the results CSV file to migrate.
    :return: None
    """

    if not _runtime.verify_filepath_exists(filepath):  # Return early when the results CSV does not yet exist on disk
        return  # Nothing to migrate

    try:  # Guard the entire migration against unexpected read or write failures
        df = _runtime.pd.read_csv(filepath)  # Load the existing results CSV into a DataFrame for inspection

        missing_cols = [
            c for c in ("dataset_name", "dataset_path") if c not in df.columns
        ]  # Identify columns absent from the existing schema

        if not missing_cols:  # Return immediately when the schema is already current
            return  # No migration required

        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Migrating old CSV schema to include dataset_name and"
            f" dataset_path{_runtime.Style.RESET_ALL}"
        )  # Log migration warning before modifying the file

        inferred_base = _runtime.os.path.normpath(
            _runtime.os.path.dirname(_runtime.os.path.dirname(filepath))
        )  # Derive the dataset directory by ascending two levels above the results file
        rel_dataset_path = "./" + _runtime.os.path.relpath(inferred_base).replace(
            _runtime.os.sep, "/"
        )  # Convert to forward-slash relative path anchored at the working directory

        if not rel_dataset_path.endswith("/"):  # Ensure a trailing slash is present on the dataset path
            rel_dataset_path += "/"  # Append trailing slash to conform to the DATASETS path format

        inferred_dataset_name = ""  # Initialize dataset name to empty string before attempting lookup

        for (
            cfg_name,
            cfg_paths,
        ) in _runtime.DATASETS.items():  # Iterate configured dataset entries to find a matching path
            cfg_name = str(cfg_name).strip()  # Normalize dataset name by removing leading/trailing spaces
            for cfg_path in cfg_paths:  # Iterate each path listed under the current dataset name
                cfg_path = str(cfg_path).strip()  # Normalize configured path by removing leading/trailing spaces
                norm_cfg = (
                    _runtime.os.path.normpath(cfg_path).replace(_runtime.os.sep, "/").rstrip("/") + "/"
                )  # Normalize the configured path for comparison
                norm_inf = (
                    _runtime.os.path.normpath(str(rel_dataset_path).strip()).replace(_runtime.os.sep, "/").rstrip("/")
                    + "/"
                )  # Normalize the inferred path for comparison
                if norm_cfg == norm_inf:  # Compare normalized paths to resolve the matching dataset name
                    inferred_dataset_name = cfg_name  # Assign the matched dataset name from the configuration
                    break  # Stop searching once a match is found
            if inferred_dataset_name:  # Exit the outer loop once the dataset name has been resolved
                break  # Match found; no need to iterate further

        if "dataset_name" not in df.columns:  # Add dataset_name column only when absent from the existing schema
            df.insert(
                0, "dataset_name", inferred_dataset_name
            )  # Insert dataset_name as the first column with the inferred value

        if "dataset_path" not in df.columns:  # Add dataset_path column only when absent from the existing schema
            df.insert(
                1, "dataset_path", rel_dataset_path
            )  # Insert dataset_path as the second column with the inferred value

        tmp_path = filepath + ".tmp"  # Define a temporary file path for atomic write safety
        df.to_csv(
            tmp_path, index=False
        )  # Write the migrated DataFrame to the temporary file before replacing the original
        _runtime.os.replace(tmp_path, filepath)  # Atomically replace the original file with the migrated version

        print(
            f"{_runtime.BackgroundColors.GREEN}Migration complete:"
            f" {_runtime.BackgroundColors.CYAN}{filepath}{_runtime.Style.RESET_ALL}"
        )  # Confirm successful schema migration to the terminal

    except Exception as e:  # Catch any error during migration to prevent aborting the main execution flow
        print(
            f"{_runtime.BackgroundColors.RED}[ERROR] CSV schema migration failed for {filepath}:"
            f" {e}{_runtime.Style.RESET_ALL}"
        )  # Log the migration failure with file context for diagnostics


def save_optimization_results(csv_path, results_list, *, _runtime):
    """
    Saves hyperparameter optimization results to a CSV file.

    :param csv_path: Path to the original dataset CSV file.
    :param results_list: List of dictionaries containing optimization results.
    :return: None
    """

    _runtime.verbose_output(
        f"{_runtime.BackgroundColors.GREEN}Saving optimization results...{_runtime.Style.RESET_ALL}"
    )  # Output the verbose message

    if not results_list:  # If the results list is empty
        print(f"{_runtime.BackgroundColors.YELLOW}No results to save.{_runtime.Style.RESET_ALL}")  # Print warning
        return  # Exit the function

    output_dir = f"{_runtime.os.path.dirname(csv_path)}/Classifiers_Hyperparameters/"  # Directory to save outputs
    _runtime.os.makedirs(output_dir, exist_ok=True)  # Create the output directory if it doesn't exist
    dataset_name = _runtime.os.path.splitext(_runtime.os.path.basename(csv_path))[
        0
    ]  # noqa: F841 - preserve legacy path evaluation
    output_path = _runtime.os.path.join(output_dir, f"{_runtime.RESULTS_FILENAME}")  # Full path to save the results CSV

    try:  # Try to save the results
        df_results = _runtime.pd.DataFrame(results_list)  # Convert results list to DataFrame
        hardware_specs = _runtime.get_hardware_specifications()  # Get system specs
        df_results["Hardware"] = (
            hardware_specs["cpu_model"]
            + " | Cores: "
            + str(hardware_specs["cores"])
            + " | RAM: "
            + str(hardware_specs["ram_gb"])
            + " GB | OS: "
            + hardware_specs["os"]
        )  # Add hardware specs column

        desired = [c for c in _runtime.HYPERPARAMETERS_RESULTS_CSV_COLUMNS if c in df_results.columns]
        df_results = df_results.loc[:, desired + [c for c in df_results.columns if c not in desired]]

        for col in df_results.columns:  # Truncate long values for readability
            col_l = col.lower()  # Lowercase column name
            if (
                "time" in col_l or "execution" in col_l or col in ("params", "hyperparameters", "hardware")
            ):  # Skip time and params columns
                continue  # Skip time and params columns
            if any(
                m in col_l for m in ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "auc", "roc")
            ):  # Verify if column holds a classification metric that must preserve full precision
                continue  # Preserve full-precision classification metric column without truncation

        _runtime.migrate_results_csv_schema(
            output_path
        )  # Migrate existing results CSV to the new schema before appending new rows

        if _runtime.verify_filepath_exists(
            output_path
        ):  # Verify if the results CSV file already exists to determine write mode
            df_results.to_csv(
                output_path, mode="a", header=False, index=False
            )  # Append new rows to existing CSV without duplicating the header
            try:  # Try to regenerate the PNG visualization using combined results from the full file
                combined_df = _runtime.pd.read_csv(
                    output_path
                )  # Load all rows including previously saved results for combined image
                png_path = _runtime.Path(output_path).with_suffix(
                    ".png"
                )  # Construct the PNG file path by replacing the CSV extension
                _runtime.generate_table_image_from_dataframe(
                    combined_df, png_path
                )  # Regenerate the table image from all accumulated results
            except Exception:  # If combined image regeneration fails, skip it without aborting the save
                pass  # Continue without image on failure to preserve CSV integrity
        else:  # If the results CSV file does not yet exist, create it normally with header included
            _runtime.generate_csv_and_image(
                df_results, output_path, is_visualizable=True
            )  # Save results CSV and generate PNG image
        print(
            f"{_runtime.BackgroundColors.GREEN}Results saved to:"
            f" {_runtime.BackgroundColors.CYAN}{output_path}{_runtime.Style.RESET_ALL}"
        )  # Print success message

        _runtime.remove_cache_file(csv_path)  # Clean up cache

    except Exception as e:  # Catch any errors during saving
        print(
            f"{_runtime.BackgroundColors.RED}Error saving results: {e}{_runtime.Style.RESET_ALL}"
        )  # Print error message
