"""Stacking result serialization and cache row normalization; no IO or locking changes.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

from typing import Any, cast

def resolve_boolean_value(value, default, *, pd):
    """
    Normalize scalar boolean-like values to a Python bool.

    :param value: Value to normalize into a boolean.
    :param default: Boolean value returned for missing or unrecognized input.
    :return: Normalized boolean value.
    """

    if isinstance(value, bool):  # Preserve native boolean values.
        return value  # Return the native boolean unchanged.

    if value is None:  # Treat None as missing.
        return default  # Return the supplied default for missing input.

    try:  # Normalize pandas missing scalars without rejecting lists or arrays.
        if bool(cast(Any, pd.isna(value))):  # Verify whether the scalar is missing.
            return default  # Return the supplied default for missing pandas values.
    except Exception:  # Continue when pandas returns a non-scalar missing mask.
        pass  # Preserve legacy tolerance for list-like values.

    if isinstance(value, (int, float)):  # Normalize numeric flags.
        return bool(value)  # Return numeric truthiness.

    if isinstance(value, str):  # Normalize common serialized flags.
        normalized_value = value.strip().lower()  # Normalize whitespace and case.
        if normalized_value in ("true", "1", "yes", "y", "on", "optimized", "optimized hyperparameters"):  # Recognize truthy strings.
            return True  # Return True for recognized truthy strings.
        if normalized_value in ("false", "0", "no", "n", "off", "default", "default hyperparameters", "", "none", "nan", "null"):  # Recognize falsy strings.
            return False  # Return False for recognized falsy strings.

    return default  # Return the default for unrecognized values.


def has_serialized_value(value, *, pd):
    """
    Determine whether a serialized metadata field carries a meaningful value.

    :param value: Serialized or native metadata value to inspect.
    :return: True when the value contains meaningful metadata, otherwise False.
    """

    if value is None:  # Treat None as missing metadata.
        return False  # Return False for missing metadata.

    try:  # Normalize pandas missing scalars without rejecting containers.
        if bool(cast(Any, pd.isna(value))):  # Verify whether the scalar is missing.
            return False  # Return False for missing pandas values.
    except Exception:  # Continue when pandas returns a non-scalar missing mask.
        pass  # Preserve tolerance for list-like metadata values.

    if isinstance(value, str):  # Normalize serialized metadata strings.
        normalized_value = value.strip()  # Remove surrounding whitespace.
        return normalized_value not in ("", "None", "none", "nan", "NaN", "null", "{}", "[]")  # Return whether the string carries data.

    return True  # Treat remaining native values as meaningful metadata.


def normalize_metadata_for_json(value, depth, *, Path, datetime, json, math, normalize_metadata_for_json, np, pd):
    """
    Normalize metadata values into deterministic JSON-compatible structures.

    :param value: Metadata value to normalize.
    :param depth: Current recursion depth.
    :return: JSON-compatible normalized value.
    """

    if depth > 8:  # Bound recursive estimator and container traversal.
        return f"{value.__class__.__module__}.{value.__class__.__name__}"  # Return deterministic class identity at the depth limit.

    if value is None:  # Preserve null metadata values.
        return None  # Return JSON null.

    try:  # Normalize pandas missing scalars before scalar serialization.
        if bool(cast(Any, pd.isna(value))):  # Verify whether the scalar is missing.
            return None  # Return JSON null for pandas missing scalars.
    except Exception:  # Continue when pandas returns a non-scalar mask.
        pass  # Preserve container and estimator processing.

    if isinstance(value, bool):  # Preserve native booleans before integer handling.
        return value  # Return boolean value unchanged.

    if isinstance(value, int):  # Preserve native integers.
        return value  # Return integer value unchanged.

    if isinstance(value, float):  # Normalize native floats.
        return value if math.isfinite(value) else None  # Return finite floats and map non-finite values to JSON null.

    if isinstance(value, str):  # Preserve strings.
        return value  # Return string value unchanged.

    if isinstance(value, np.generic):  # Normalize NumPy scalar values.
        return normalize_metadata_for_json(value.item(), depth + 1)  # Return normalized Python scalar.

    if isinstance(value, np.ndarray):  # Normalize NumPy arrays.
        return normalize_metadata_for_json(value.tolist(), depth + 1)  # Return normalized nested list.

    if isinstance(value, Path):  # Normalize pathlib paths.
        return str(value)  # Return path text.

    if isinstance(value, (datetime.datetime, datetime.date)):  # Normalize datetime values.
        return value.isoformat()  # Return ISO-8601 text.

    if isinstance(value, dict):  # Normalize mappings with deterministic key order.
        return {str(key): normalize_metadata_for_json(item_value, depth + 1) for key, item_value in sorted(value.items(), key=lambda item: str(item[0]))}  # Return normalized mapping.

    if isinstance(value, (list, tuple)):  # Normalize ordered collections.
        return [normalize_metadata_for_json(item, depth + 1) for item in value]  # Return normalized list preserving order.

    if isinstance(value, set):  # Normalize unordered collections deterministically.
        normalized_items = [normalize_metadata_for_json(item, depth + 1) for item in value]  # Normalize every set item.
        return sorted(normalized_items, key=lambda item: json.dumps(item, sort_keys=True, default=str))  # Return deterministically ordered set values.

    class_name = f"{value.__class__.__module__}.{value.__class__.__name__}"  # Build deterministic object class identity.

    if isinstance(value, type):  # Normalize class objects.
        return f"{value.__module__}.{value.__qualname__}"  # Return deterministic class path.

    if callable(value):  # Normalize callable objects without memory addresses.
        return f"{getattr(value, '__module__', value.__class__.__module__)}.{getattr(value, '__qualname__', value.__class__.__name__)}"  # Return callable identity text.

    if hasattr(value, "get_params"):  # Normalize estimator-like objects through their exposed parameters.
        try:  # Read shallow parameters to avoid recursive estimator expansion loops.
            estimator_params = value.get_params(deep=False)  # Read top-level estimator parameters.
            return {"estimator_class": class_name, "parameters": normalize_metadata_for_json(estimator_params, depth + 1)}  # Return estimator class and normalized parameters.
        except Exception:  # Fall back to class identity when estimator parameters are unavailable.
            return {"estimator_class": class_name}  # Return deterministic estimator class identity.

    try:  # Extract public object attributes when available.
        public_attrs = {key: attr_value for key, attr_value in vars(value).items() if not str(key).startswith("_") and not callable(attr_value)}  # Collect public non-callable attributes.
    except Exception:  # Use class identity for objects without inspectable attributes.
        public_attrs = {}  # Normalize unavailable attributes to an empty mapping.

    if public_attrs:  # Preserve meaningful public object state when present.
        return {"object_class": class_name, "attributes": normalize_metadata_for_json(public_attrs, depth + 1)}  # Return class identity plus normalized attributes.

    return {"object_class": class_name}  # Return deterministic class identity for opaque objects.


def serialize_effective_estimator_parameters(model, *, json, normalize_metadata_for_json):
    """
    Serialize effective estimator parameters into deterministic JSON.

    :param model: Estimator object whose effective parameters should be serialized.
    :return: JSON string containing normalized estimator parameters.
    """

    try:  # Prefer sklearn-style parameter extraction when available.
        params = model.get_params(deep=True) if hasattr(model, "get_params") else {}  # Read effective estimator parameters.
    except Exception:  # Fall back to deterministic model identity when parameter extraction fails.
        params = {"estimator_class": f"{model.__class__.__module__}.{model.__class__.__name__}"}  # Store deterministic estimator class identity.

    if hasattr(model, "training_config_"):  # Include fitted device and effective neural training outcome when available
        params = dict(params)  # Copy estimator parameters before adding fitted audit metadata
        params["effective_training_configuration"] = getattr(model, "training_config_")  # Record selected device, epochs, validation, and batch controls
    normalized_params = normalize_metadata_for_json(params)  # Normalize parameters into JSON-compatible values.
    return json.dumps(normalized_params, sort_keys=True, allow_nan=False)  # Return deterministic valid JSON.


def serialize_result_hyperparameters(
    model_name,
    hyperparams_map,
    effective_hyperparameters,
    *,
    json,
    normalize_metadata_for_json,
):
    """
    Serialize row hyperparameters from the evaluated estimator or applied mapping.

    :param model_name: Configured classifier name used for mapping lookup.
    :param hyperparams_map: Optional model-name mapping of applied optimized parameters.
    :param effective_hyperparameters: Optional effective parameters read from the evaluated estimator.
    :return: JSON string with row hyperparameters, or None when no source exists.
    """

    if effective_hyperparameters is not None:  # Prefer parameters read from the estimator that was evaluated.
        if isinstance(effective_hyperparameters, str):  # Preserve pre-serialized estimator parameters.
            return effective_hyperparameters  # Return existing JSON payload.
        normalized_effective = normalize_metadata_for_json(effective_hyperparameters)  # Normalize native estimator parameters.
        return json.dumps(normalized_effective, sort_keys=True, allow_nan=False)  # Return deterministic valid JSON.

    if hyperparams_map and hyperparams_map.get(model_name) is not None:  # Fall back to the applied parameter mapping for legacy callers.
        normalized_mapped = normalize_metadata_for_json(hyperparams_map.get(model_name))  # Normalize mapped parameters before serialization.
        return json.dumps(normalized_mapped, sort_keys=True, allow_nan=False)  # Return deterministic valid JSON.

    return None  # Return no payload when no parameter source exists.


def parse_historical_feature_names(result_entry, *, ast, json):
    """
    Parse the ordered feature schema persisted by one historical result row.

    :param result_entry: Canonical historical result row.
    :return: Ordered feature names, or None when provenance is unusable.
    """

    value = result_entry.get("features_list")  # Prefer the model input schema stored by result construction.
    if isinstance(value, str):  # Decode the CSV representation.
        try:
            value = json.loads(value)  # Parse deterministic JSON lists.
        except Exception:
            try:
                value = ast.literal_eval(value)  # Preserve legacy Python-list serialization without executing code.
            except Exception:
                return None  # Refuse otherwise ambiguous representations.
    if not isinstance(value, (list, tuple)):  # Require an ordered collection.
        return None  # Reject absent or scalar feature metadata.
    names = [str(feature) for feature in value]  # Normalize the same way as artifact construction.
    return names if names else None  # Require at least one model feature.


def deserialize_cache_dataframe(
    df_cache,
    *,
    PHASE_RUNTIME_COLUMNS,
    build_resume_cache_key,
    coerce_runtime_seconds,
    parse_persisted_experiment_run_value,
    pd,
    resolve_boolean_value,
    resolve_persisted_augmentation_ratio,
    resolve_persisted_data_augmentation_enabled,
    resolve_persisted_feature_selection_enabled,
    safe_load_json,
):
    """
    Deserialize prepared cache rows into the production resume dictionary.

    :param df_cache: Prepared cache DataFrame using the canonical schema.
    :return: Dictionary mapping full resume identities to result entries.
    """

    cache_dict = {}  # Initialize the resume dictionary returned to production callers.

    for _, row in df_cache.iterrows():  # Deserialize every validated cache row.
        def cache_row_value(column_name: str, default: Any = None) -> Any:
            value = row.get(column_name, default)  # Retrieve one scalar value from the cache row.
            return default if value is None or bool(cast(Any, pd.isna(value))) else value  # Normalize missing pandas scalars to the provided default.

        feature_set = str(cache_row_value("feature_set", ""))  # Read the feature-set identity.
        model_name = str(cache_row_value("model_name", ""))  # Read the classifier identity.
        if not feature_set.strip() or not model_name.strip():  # Reject rows that cannot form a meaningful resume identity.
            raise ValueError("Cache row has an empty feature-set or model identity")  # Surface invalid cache content to recovery logic.
        execution_mode_row = str(cache_row_value("execution_mode", "separate_files"))  # Read the execution mode.
        data_source_row = str(cache_row_value("data_source", "Original"))  # Read the data-source label.
        experiment_mode_row = str(cache_row_value("experiment_mode", "original_only"))  # Read the experiment mode.
        aug_ratio_value = cache_row_value("augmentation_ratio", None)  # Read augmentation ratio metadata when present.
        aug_ratio_row = resolve_persisted_augmentation_ratio(experiment_mode_row, aug_ratio_value)  # Normalize augmentation ratio metadata.
        attack_types_raw_row = safe_load_json(cache_row_value("attack_types_combined", None))  # Deserialize combined attack metadata.
        attack_types_list_row = attack_types_raw_row if isinstance(attack_types_raw_row, list) else None  # Normalize combined attack metadata.
        hyperparameter_mode_row = str(cache_row_value("hyperparameter_mode", "Default Hyperparameters"))  # Read explicit hyperparameter mode metadata.
        hyperparameters_enabled_row = resolve_boolean_value(cache_row_value("hyperparameters_enabled", False), hyperparameter_mode_row == "Optimized Hyperparameters")  # Normalize the hyperparameter identity dimension.
        cache_key = build_resume_cache_key(execution_mode_row, data_source_row, experiment_mode_row, aug_ratio_row, attack_types_list_row, feature_set, model_name, hyperparameters_enabled_row)  # Build the complete production resume identity.

        result_entry = {  # Reconstruct the production result entry without changing its established structure.
            "model": cache_row_value("model", ""),  # Restore concrete estimator metadata.
            "dataset": cache_row_value("dataset", ""),  # Restore dataset identity metadata.
            "execution_mode": execution_mode_row,  # Restore execution-mode metadata.
            "attack_types_combined": cache_row_value("attack_types_combined", None),  # Restore serialized combined attack metadata.
            "feature_set": feature_set,  # Restore feature-set metadata.
            "hyperparameter_mode": hyperparameter_mode_row,  # Restore explicit hyperparameter-mode metadata.
            "classifier_type": cache_row_value("classifier_type", ""),  # Restore classifier grouping metadata.
            "model_name": model_name,  # Restore configured classifier identity.
            "exported_model_filename": cache_row_value("exported_model_filename", None),  # Restore the exact classifier artifact basename when present.
            "data_source": data_source_row,  # Restore data-source metadata.
            "experiment_id": cache_row_value("experiment_id", None),  # Restore experiment identity metadata.
            "experiment_run": parse_persisted_experiment_run_value(cache_row_value("experiment_run", 1), "experiment_run"),  # Restore run metadata with legacy run 1 fallback.
            "experiment_mode": experiment_mode_row,  # Restore experiment-mode metadata.
            "augmentation_ratio": aug_ratio_row,  # Restore normalized augmentation ratio metadata.
            "feature_selection_enabled": resolve_persisted_feature_selection_enabled(feature_set, cache_row_value("feature_selection_enabled", False)),  # Restore normalized feature-selection metadata.
            "hyperparameters_enabled": hyperparameters_enabled_row,  # Restore normalized hyperparameter metadata.
            "data_augmentation_enabled": resolve_persisted_data_augmentation_enabled(experiment_mode_row, aug_ratio_row, cache_row_value("data_augmentation_enabled", False)),  # Restore normalized augmentation metadata.
            "n_features": int(n_features_value) if (n_features_value := cache_row_value("n_features", None)) is not None else None,  # Restore feature-count metadata.
            "n_samples_train": int(n_samples_train_value) if (n_samples_train_value := cache_row_value("n_samples_train", None)) is not None else None,  # Restore training sample count.
            "n_samples_test": int(n_samples_test_value) if (n_samples_test_value := cache_row_value("n_samples_test", None)) is not None else None,  # Restore test sample count.
            "accuracy": float(accuracy_value) if (accuracy_value := cache_row_value("accuracy", None)) is not None else None,  # Restore accuracy.
            "weighted_precision": float(weighted_precision_value) if (weighted_precision_value := cache_row_value("weighted_precision", None)) is not None else None,  # Restore canonical weighted precision.
            "weighted_recall": float(weighted_recall_value) if (weighted_recall_value := cache_row_value("weighted_recall", None)) is not None else None,  # Restore canonical weighted recall.
            "weighted_f1_score": float(weighted_f1_value) if (weighted_f1_value := cache_row_value("weighted_f1_score", None)) is not None else None,  # Restore canonical weighted F1.
            "macro_f1_score": float(macro_f1_value) if (macro_f1_value := cache_row_value("macro_f1_score", None)) is not None else None,  # Restore macro F1 when present.
            "per_class_f1_scores": cache_row_value("per_class_f1_scores", None),  # Restore deterministic per-class F1 JSON when present.
            "fpr": float(fpr_value) if (fpr_value := cache_row_value("fpr", None)) is not None else None,  # Restore false-positive rate.
            "fnr": float(fnr_value) if (fnr_value := cache_row_value("fnr", None)) is not None else None,  # Restore false-negative rate.
            "elapsed_time_s": float(elapsed_time_value) if (elapsed_time_value := cache_row_value("elapsed_time_s", None)) is not None else None,  # Restore elapsed-time metadata.
            "cv_method": cache_row_value("cv_method", None),  # Restore evaluation-method metadata.
            "top_features": safe_load_json(cache_row_value("features_list", None)),  # Rebuild the duplicate final-export field from canonical feature metadata.
            "rfe_ranking": safe_load_json(cache_row_value("rfe_ranking", None)),  # Restore RFE ranking metadata.
            "hyperparameters": safe_load_json(cache_row_value("hyperparameters", None)),  # Restore effective hyperparameter metadata.
            "features_list": safe_load_json(cache_row_value("features_list", None)),  # Restore canonical feature metadata.
            "Hardware": cache_row_value("Hardware", None),  # Restore optional hardware metadata.
        }  # Complete the compatible production result entry.

        for column in PHASE_RUNTIME_COLUMNS:
            if column in row.index:
                result_entry[column] = coerce_runtime_seconds(cache_row_value(column))
        if "hpo_parameter_sources" in row.index and cache_row_value("hpo_parameter_sources") is not None:
            result_entry["hpo_parameter_sources"] = str(cache_row_value("hpo_parameter_sources"))
        cache_dict[cache_key] = result_entry  # Register the latest row for this resume identity.

    return cache_dict  # Return all validated and deserialized cache entries.


def build_cache_identity_from_row(
    row,
    *,
    build_resume_cache_key,
    resolve_hyperparameter_mode_from_row,
    resolve_persisted_augmentation_ratio,
    safe_load_json,
):
    """
    Build the resume identity tuple for a normalized cache row.

    :param row: Mapping-like row containing cache metadata.
    :return: Hashable resume identity tuple.
    """

    attack_types_raw = safe_load_json(row.get("attack_types_combined", None))  # Decode serialized attack type metadata.
    attack_types_list = attack_types_raw if isinstance(attack_types_raw, list) else None  # Normalize attack type metadata to a list or None.
    augmentation_ratio_value = row.get("augmentation_ratio", None)  # Read augmentation ratio metadata.
    augmentation_ratio = resolve_persisted_augmentation_ratio(row.get("experiment_mode", "original_only"), augmentation_ratio_value)  # Normalize augmentation ratio for the resume key.
    hyperparameter_mode = resolve_hyperparameter_mode_from_row(row)  # Resolve explicit HP mode.
    hyperparameters_enabled = hyperparameter_mode == "Optimized Hyperparameters"  # Convert HP mode to the boolean identity dimension.

    return build_resume_cache_key(
        str(row.get("execution_mode", "separate_files")),
        str(row.get("data_source", "Original")),
        str(row.get("experiment_mode", "original_only")),
        augmentation_ratio,
        attack_types_list,
        str(row.get("feature_set", "")),
        str(row.get("model_name", "")),
        hyperparameters_enabled,
    )  # Return the existing resume identity tuple.


def normalize_cache_dataframe(
    df,
    config,
    expected_experiment_run,
    source_path,
    *,
    CONFIG,
    add_hardware_column,
    get_cache_results_csv_columns,
    get_current_experiment_run,
    normalize_experiment_run_column,
    normalize_result_feature_metadata,
    normalize_stacking_metric_columns,
    pd,
    resolve_hyperparameter_mode_from_row,
    resolve_persisted_augmentation_ratio,
    resolve_persisted_data_augmentation_enabled,
    resolve_persisted_feature_selection_enabled,
    validate_experiment_runs,
):
    """
    Normalize cache rows from current and legacy temporary cache schemas.

    :param df: Cache DataFrame to normalize.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Cache DataFrame using the canonical temporary cache schema.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    normalized_df = normalize_stacking_metric_columns(df)  # Populate canonical weighted metrics from legacy columns without mutating caller data.
    normalized_df.columns = normalized_df.columns.str.strip()  # Normalize column names before schema migration.
    normalized_df = normalized_df.loc[:, ~normalized_df.columns.duplicated()]  # Preserve first duplicate column before canonical ordering.
    cache_columns = get_cache_results_csv_columns(config)  # Resolve canonical cache column order.
    methods_cfg = config.get("stacking", {}).get("methods", {})  # Read active stacking method toggles.
    feature_selection_default = bool(methods_cfg.get("feature_selection", True))  # Resolve default FS flag for current execution context.

    if "features_list" not in normalized_df.columns and "top_features" in normalized_df.columns:  # Migrate duplicate legacy feature metadata.
        normalized_df["features_list"] = normalized_df["top_features"]  # Store legacy top_features payload under the canonical field.
    elif "features_list" in normalized_df.columns and "top_features" in normalized_df.columns:  # Fill missing canonical feature metadata from legacy duplicate payloads.
        missing_features_mask = normalized_df["features_list"].isna()  # Locate rows with missing canonical feature metadata.
        normalized_df.loc[missing_features_mask, "features_list"] = normalized_df.loc[missing_features_mask, "top_features"]  # Fill canonical feature metadata from legacy duplicate data.

    if "hyperparameter_mode" not in normalized_df.columns:  # Add explicit HP mode column for legacy cache files.
        normalized_df["hyperparameter_mode"] = None  # Initialize HP mode before row-wise resolution.

    if "hyperparameters_enabled" not in normalized_df.columns:  # Add HP boolean column for legacy or partial rows.
        normalized_df["hyperparameters_enabled"] = False  # Initialize HP boolean before row-wise resolution.

    if "hyperparameters" not in normalized_df.columns:  # Add HP metadata column when absent.
        normalized_df["hyperparameters"] = None  # Preserve canonical schema when no HP metadata exists.

    if "augmentation_ratio" not in normalized_df.columns:  # Add augmentation ratio when absent.
        normalized_df["augmentation_ratio"] = None  # Preserve canonical schema when no augmentation ratio exists.

    if "feature_selection_enabled" not in normalized_df.columns:  # Add FS flag when absent.
        normalized_df["feature_selection_enabled"] = feature_selection_default  # Initialize FS flag from current method context.

    if "data_augmentation_enabled" not in normalized_df.columns:  # Add DA flag when absent.
        normalized_df["data_augmentation_enabled"] = False  # Initialize DA flag before row-level resolution.

    if "Hardware" not in normalized_df.columns and "Hardware" in cache_columns:  # Add cache hardware metadata using final-result semantics.
        normalized_df = add_hardware_column(normalized_df, cache_columns)  # Populate current hardware metadata for legacy cache rows.

    run_index = get_current_experiment_run(config) if expected_experiment_run is None else validate_experiment_runs(expected_experiment_run, "filename experiment_run")  # Resolve filename-aware run metadata.
    normalized_df = normalize_experiment_run_column(normalized_df, run_index, source_path)  # Add or validate persisted run metadata without lossy conversion.
    normalized_df["hyperparameter_mode"] = normalized_df.apply(resolve_hyperparameter_mode_from_row, axis=1)  # Resolve HP mode deterministically for every row.
    normalized_df["hyperparameters_enabled"] = normalized_df["hyperparameter_mode"].map(lambda value: value == "Optimized Hyperparameters")  # Keep HP boolean synchronized with HP mode.
    normalized_df["augmentation_ratio"] = normalized_df.apply(lambda row: resolve_persisted_augmentation_ratio(row.get("experiment_mode", "original_only"), row.get("augmentation_ratio", None)), axis=1)  # Normalize baseline and augmented ratio metadata.
    normalized_df["feature_selection_enabled"] = normalized_df.apply(lambda row: resolve_persisted_feature_selection_enabled(row.get("feature_set", ""), row.get("feature_selection_enabled", feature_selection_default)), axis=1)  # Normalize row-level FS metadata.
    normalized_df["data_augmentation_enabled"] = normalized_df.apply(lambda row: resolve_persisted_data_augmentation_enabled(row.get("experiment_mode", "original_only"), row.get("augmentation_ratio", None), row.get("data_augmentation_enabled", False)), axis=1)  # Normalize row-level DA metadata.

    for column in cache_columns:  # Ensure every canonical cache column exists.
        if column not in normalized_df.columns:  # Add missing canonical cache columns.
            normalized_df[column] = None  # Initialize missing canonical values with None.

    normalized_df = pd.DataFrame([normalize_result_feature_metadata(row) for row in normalized_df.to_dict("records")], columns=normalized_df.columns) if not normalized_df.empty else normalized_df  # Normalize only provably matching historical feature lists before cache identity validation.
    normalized_df = normalized_df[cache_columns]  # Apply canonical cache column order and drop duplicate legacy-only fields.

    return normalized_df  # Return normalized cache rows.


def deduplicate_cache_dataframe(df, *, build_cache_identity_from_row):
    """
    Remove duplicate cache rows using the resume identity tuple.

    :param df: Normalized cache DataFrame.
    :return: Deduplicated cache DataFrame.
    """

    if df.empty:  # Return immediately when no cache rows exist.
        return df  # Preserve empty DataFrame schema.

    deduped_df = df.copy()  # Work on a copy before adding the transient identity column.
    deduped_df["cache_identity"] = deduped_df.apply(build_cache_identity_from_row, axis=1)  # Build one identity per cache row.
    deduped_df = deduped_df.drop_duplicates(subset=["cache_identity"], keep="last")  # Keep the most recent row for each resume identity.
    deduped_df = deduped_df.drop(columns=["cache_identity"])  # Remove transient identity column before writing.

    return deduped_df  # Return deduplicated cache rows.


def flatten_and_serialize_results(
    results_list,
    *,
    has_serialized_value,
    json,
    normalize_metadata_for_json,
    normalize_result_feature_metadata,
    parse_persisted_experiment_run_value,
    resolve_boolean_value,
    resolve_persisted_augmentation_ratio,
    resolve_persisted_data_augmentation_enabled,
    resolve_persisted_feature_selection_enabled,
):
    """
    Flattens result dictionaries, truncates numeric metrics, and JSON-serializes nested fields.

    :param results_list: List of result dictionaries from classifier evaluation
    :return: List of flattened and serialized row dictionaries ready for DataFrame construction
    """

    flat_rows = []  # Initialize list to collect flattened rows
    for res in results_list:  # Iterate over each result dictionary
        row = normalize_result_feature_metadata(res)  # Exclude reserved sequence metadata only when the reported model input count agrees.
        row["experiment_run"] = parse_persisted_experiment_run_value(row.get("experiment_run", 1), "experiment_run")  # Persist explicit run metadata with legacy run 1 fallback.
        row["augmentation_ratio"] = resolve_persisted_augmentation_ratio(row.get("experiment_mode", "original_only"), row.get("augmentation_ratio", None))  # Normalize baseline ratio metadata before DataFrame construction.
        row["feature_selection_enabled"] = resolve_persisted_feature_selection_enabled(row.get("feature_set", ""), row.get("feature_selection_enabled", False))  # Normalize row-level feature-selection metadata.
        row["data_augmentation_enabled"] = resolve_persisted_data_augmentation_enabled(row.get("experiment_mode", "original_only"), row.get("augmentation_ratio", None), row.get("data_augmentation_enabled", False))  # Normalize row-level data-augmentation metadata.

        for metric in ["accuracy", "weighted_precision", "weighted_recall", "weighted_f1_score", "macro_f1_score", "fpr", "fnr"]:  # Iterate over canonical numeric metric field names.
            if metric in row and row[metric] is not None:  # If metric field is present and has a value
                row[metric] = row[metric]  # Preserve full float precision for classification metrics

        if "features_list" not in row and "top_features" in row:  # Populate features_list from legacy top_features when only the duplicate field exists.
            row["features_list"] = row["top_features"]  # Preserve feature metadata under the canonical field.
        if "features_list" in row and not isinstance(row["features_list"], str):  # If features_list is not yet a JSON string
            row["features_list"] = json.dumps(row["features_list"])  # Serialize features list to JSON string
        if "top_features" in row and not isinstance(row["top_features"], str):  # If top_features is not yet a JSON string
            row["top_features"] = json.dumps(row["top_features"])  # Serialize top features to JSON string
        if "rfe_ranking" in row and row["rfe_ranking"] is not None and not isinstance(row["rfe_ranking"], str):  # If rfe_ranking is present and not yet serialized
            row["rfe_ranking"] = json.dumps(row["rfe_ranking"])  # Serialize RFE ranking to JSON string
        if "hyperparameters" in row and row["hyperparameters"] is not None and not isinstance(row["hyperparameters"], str):  # If hyperparameters is present and not yet serialized
            row["hyperparameters"] = json.dumps(normalize_metadata_for_json(row["hyperparameters"]), sort_keys=True, allow_nan=False)  # Serialize hyperparameters as deterministic valid JSON.

        if "hyperparameter_mode" not in row or not has_serialized_value(row["hyperparameter_mode"]):  # Populate explicit HP mode when the row does not carry one.
            row["hyperparameter_mode"] = "Optimized Hyperparameters" if resolve_boolean_value(row.get("hyperparameters_enabled"), False) else "Default Hyperparameters"  # Derive HP mode from the semantic HP flag only.
        row["feature_selection_enabled"] = resolve_persisted_feature_selection_enabled(row.get("feature_set", ""), row.get("feature_selection_enabled", False))  # Reapply feature-selection semantics after legacy defaults.
        row["hyperparameters_enabled"] = row["hyperparameter_mode"] == "Optimized Hyperparameters"  # Keep HP boolean aligned with explicit HP mode
        row["data_augmentation_enabled"] = resolve_persisted_data_augmentation_enabled(row.get("experiment_mode", "original_only"), row.get("augmentation_ratio", None), row.get("data_augmentation_enabled", False))  # Reapply data-augmentation semantics after legacy defaults.

        flat_rows.append(row)  # Append the processed row to the flat list
    return flat_rows  # Return the list of flattened and serialized rows


def validate_cache_result_payload(
    result_entry,
    config,
    *,
    CONFIG,
    assert_predictive_feature_schema,
    flatten_and_serialize_results,
    get_cache_results_csv_columns,
    get_current_experiment_run,
    has_serialized_value,
    json,
    parse_persisted_experiment_run_value,
    pd,
    prepare_cache_dataframe,
):
    """
    Validate that one completed atomic result can form a complete canonical cache row.

    :param result_entry: Fully computed classifier result entry.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    raw_feature_names = result_entry.get("features_list")
    if isinstance(raw_feature_names, str):
        try:
            raw_feature_names = json.loads(raw_feature_names)
        except (ValueError, TypeError) as exc:
            raise ValueError("New cache result has invalid serialized predictive feature list") from exc
    if not isinstance(raw_feature_names, (list, tuple)):
        raise ValueError("New cache result requires an ordered predictive feature list")
    assert_predictive_feature_schema(raw_feature_names, "new cache result", expected_width=int(result_entry["n_features"]))
    flat_rows = flatten_and_serialize_results([result_entry])  # Serialize the atomic result through the production result flattener.
    if not flat_rows:  # Reject empty serialization before touching the cache file.
        raise ValueError("Cache result serialization produced no rows")  # Raise a persistence-blocking validation error.

    row_run = parse_persisted_experiment_run_value(flat_rows[0].get("experiment_run", get_current_experiment_run(config)), "experiment_run")  # Resolve row run without lossy conversion.
    row_df = prepare_cache_dataframe(pd.DataFrame([flat_rows[0]]), config=config, expected_experiment_run=row_run, source_path="cache result row")  # Normalize the row through the production cache schema.
    cache_columns = get_cache_results_csv_columns(config)  # Resolve the canonical temporary cache column order.
    missing_columns = [column for column in cache_columns if column not in row_df.columns]  # Locate missing canonical cache columns.
    if missing_columns:  # Reject rows that cannot satisfy the configured cache schema.
        raise ValueError(f"Cache result row missing required columns: {missing_columns}")  # Raise with precise missing column names.

    row_values = row_df.iloc[0].to_dict()  # Convert the normalized row to scalar metadata for required-field validation.
    required_payload_columns = [  # List the fields required to identify and recover a completed atomic classifier result.
        "experiment_id",  # Require the existing experiment identifier for traceability.
        "experiment_run",  # Require explicit run metadata for auditability.
        "experiment_mode",  # Require original-only versus augmented mode.
        "execution_mode",  # Require separate-files versus combined-files mode.
        "data_source",  # Require the source label that separates original and augmented rows.
        "dataset",  # Require dataset identity metadata in the persisted payload.
        "augmentation_ratio",  # Require explicit numeric baseline or augmented ratio metadata.
        "feature_set",  # Require feature-set identity.
        "hyperparameter_mode",  # Require default versus optimized hyperparameter identity.
        "classifier_type",  # Require individual versus stacking classifier grouping.
        "model_name",  # Require classifier identity.
        "model",  # Require concrete estimator class metadata.
        "n_features",  # Require feature-count metadata.
        "n_samples_train",  # Require training sample count.
        "n_samples_test",  # Require test sample count.
        "accuracy",  # Require completed accuracy metric.
        "weighted_precision",  # Require completed support-weighted precision.
        "weighted_recall",  # Require completed support-weighted recall.
        "weighted_f1_score",  # Require completed authoritative support-weighted F1.
        "fpr",  # Require completed false-positive-rate metric.
        "fnr",  # Require completed false-negative-rate metric.
        "elapsed_time_s",  # Require elapsed-time metric.
        "cv_method",  # Require evaluation method metadata.
        "hyperparameters",  # Require effective estimator parameter metadata.
        "features_list",  # Require complete feature payload for resume and exports.
    ]  # Complete required payload list.
    missing_values = [column for column in required_payload_columns if not has_serialized_value(row_values.get(column, None))]  # Locate required fields without meaningful values.
    if missing_values:  # Reject incomplete result rows before disk persistence.
        raise ValueError(f"Cache result row missing required values: {missing_values}")  # Raise with precise missing value names.

    if str(row_values.get("execution_mode", "")) == "combined_files" and not has_serialized_value(row_values.get("attack_types_combined", None)):  # Require combined attack scope when combined-files mode is active.
        raise ValueError("Cache result row missing combined attack scope")  # Raise before writing an ambiguous combined-files row.
    if str(row_values.get("experiment_mode", "")) in ("original_plus_augmented", "original_training_augmented_testing") and not has_serialized_value(row_values.get("augmentation_ratio", None)):  # Require the exact ratio for augmented rows.
        raise ValueError("Cache result row missing augmentation ratio")  # Raise before writing an ambiguous augmented row.


def build_classifier_result_entry(
    model_class,
    file,
    execution_mode_str,
    attack_types_combined,
    feature_set_name,
    classifier_type,
    model_name,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    n_features,
    n_samples_train,
    n_samples_test,
    metrics_tuple,
    subset_feature_names,
    hyperparams_map,
    hyperparameters_enabled,
    effective_hyperparameters,
    experiment_run,
    phase_runtime_fields,
    *,
    PHASE_RUNTIME_COLUMNS,
    assert_predictive_feature_schema,
    json,
    os,
    resolve_canonical_dataset_identity,
    resolve_persisted_augmentation_ratio,
    serialize_result_hyperparameters,
    validate_experiment_runs,
):
    """
    Build a standardized result entry dictionary for classifier evaluation results.

    :param model_class: Class name of the model
    :param file: Path to the dataset file
    :param execution_mode_str: Execution mode string ('separate_files' or 'combined_files')
    :param attack_types_combined: List of attack types for combined files evaluation or None
    :param feature_set_name: Name of the feature set used
    :param classifier_type: Type of classifier ('Individual' or 'Stacking')
    :param model_name: Name of the model
    :param data_source_label: Label for the data source
    :param experiment_id: Unique experiment identifier
    :param experiment_mode: Experiment mode string
    :param augmentation_ratio: Augmentation ratio or None
    :param n_features: Number of features used
    :param n_samples_train: Number of training samples
    :param n_samples_test: Number of test samples
    :param metrics_tuple: Tuple preserving (accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, elapsed, predictions) with macro and per-class F1 appended.
    :param subset_feature_names: List of feature names used
    :param hyperparams_map: Dictionary mapping model names to hyperparameters
    :param effective_hyperparameters: Effective parameters read from the estimator evaluated for this row
    :param experiment_run: One-based repeated experiment run index
    :param phase_runtime_fields: Phase-separated runtime fields in seconds
    :return: Dictionary containing the result entry
    """

    acc, weighted_precision, weighted_recall, weighted_f1, fpr, fnr, elapsed = metrics_tuple[:7]  # Preserve established metric tuple positions.
    macro_f1, per_class_f1 = metrics_tuple[8:10]  # Read metrics appended after the unchanged prediction position.
    run_index = validate_experiment_runs(experiment_run, "experiment_run")  # Validate row-level run metadata.
    dataset_identity = resolve_canonical_dataset_identity(file, True) if execution_mode_str == "combined_files" else os.path.relpath(file)  # Resolve result-row dataset identity by execution mode.
    persisted_augmentation_ratio = resolve_persisted_augmentation_ratio(experiment_mode, augmentation_ratio)  # Resolve explicit baseline or augmented ratio metadata.
    subset_feature_names = assert_predictive_feature_schema(subset_feature_names, "new classifier result", expected_width=int(n_features))  # Never persist sequence-only columns in newly computed classifier results.
    serialized_hyperparameters = serialize_result_hyperparameters(model_name, hyperparams_map=hyperparams_map, effective_hyperparameters=effective_hyperparameters)  # Resolve effective estimator parameters for CSV persistence.
    runtime_fields = {column: None for column in PHASE_RUNTIME_COLUMNS}  # Initialize all phase runtime fields for legacy-safe row creation.
    runtime_fields.update(phase_runtime_fields or {})  # Overlay measured and artifact-backed runtimes when supplied.
    return {
        "model": model_class,  # Model class name for identification
        "dataset": dataset_identity,  # Store the resolved dataset identity for CSV exports
        "execution_mode": execution_mode_str,  # Execution mode (separate_files or combined_files)
        "attack_types_combined": json.dumps(attack_types_combined) if attack_types_combined else None,  # JSON-serialized attack types or None
        "feature_set": feature_set_name,  # Name of the feature set evaluated
        "hyperparameter_mode": "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters",  # Explicit HP mode for result separation and resume safety
        "classifier_type": classifier_type,  # Classifier type (Individual or Stacking)
        "model_name": model_name,  # Model name for result identification
        "exported_model_filename": None,  # Leave artifact identity empty until a real classifier export or validated load succeeds.
        "data_source": data_source_label,  # Data source label for experiment traceability
        "experiment_id": experiment_id,  # Unique experiment identifier
        "experiment_run": run_index,  # Persist repeated-run index for auditability.
        "experiment_mode": experiment_mode,  # Persist original-only or augmented-testing semantics.
        "augmentation_ratio": persisted_augmentation_ratio,  # Augmentation ratio with 0.0 for original-only rows
        "n_features": n_features,  # Number of features used in evaluation
        "n_samples_train": n_samples_train,  # Number of training samples
        "n_samples_test": n_samples_test,  # Number of test samples
        "accuracy": acc,  # Accuracy as raw float
        "weighted_precision": weighted_precision,  # Support-weighted precision as raw float.
        "weighted_recall": weighted_recall,  # Support-weighted recall as raw float.
        "weighted_f1_score": weighted_f1,  # Authoritative support-weighted F1 as raw float.
        "macro_f1_score": macro_f1,  # Unweighted mean per-class F1 as raw float.
        "per_class_f1_scores": per_class_f1,  # Deterministic CSV-safe per-class F1 JSON.
        "fpr": fpr,  # False positive rate as raw float
        "fnr": fnr,  # False negative rate as raw float
        "elapsed_time_s": int(round(elapsed)),  # Rounded elapsed time in seconds
        "preprocessing_time_s": runtime_fields.get("preprocessing_time_s"),  # Preprocessing runtime in seconds.
        "feature_selection_time_s": runtime_fields.get("feature_selection_time_s"),  # Feature-selection runtime in seconds.
        "hyperparameter_optimization_time_s": runtime_fields.get("hyperparameter_optimization_time_s"),  # Hyperparameter optimization runtime in seconds.
        **({"hpo_parameter_sources": runtime_fields["hpo_parameter_sources"]} if runtime_fields.get("hpo_parameter_sources") else {}),
        "training_time_s": runtime_fields.get("training_time_s"),  # Model fit runtime in seconds.
        "inference_time_s": runtime_fields.get("inference_time_s"),  # Model prediction runtime in seconds.
        "cv_method": "StratifiedKFold(n_splits=10)",  # Cross-validation method description
        "top_features": json.dumps(subset_feature_names),  # JSON-serialized subset feature names
        "rfe_ranking": None,  # RFE ranking placeholder (not computed here)
        "hyperparameters": serialized_hyperparameters,  # JSON-serialized effective estimator hyperparameters
        "features_list": subset_feature_names,  # Raw list of feature names for downstream use
    }  # Return the constructed result entry dictionary
