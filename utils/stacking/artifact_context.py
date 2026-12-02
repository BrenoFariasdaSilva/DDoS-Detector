"""Model artifact context and fingerprint validation; keep recovery ownership in the entry point.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

def build_stacking_model_artifact_context(
    dataset_csv_path,
    source_files,
    execution_mode_str,
    attack_types_combined,
    target_column,
    model_name,
    model,
    feature_set,
    input_feature_names,
    model_feature_names,
    label_classes,
    transformer,
    hyperparameters_enabled,
    experiment_run,
    random_state,
    *,
    LabelEncoder,
    Path,
    StandardScaler,
    assert_predictive_feature_schema,
    normalize_metadata_for_json,
    np,
    sys,
    validate_experiment_runs,
):
    """
    Build the deterministic compatibility identity for one original-trained classifier.

    :param dataset_csv_path: Dataset file or directory identity.
    :param source_files: Ordered original source files used to build the dataset.
    :param execution_mode_str: Separate-files or combined-files execution mode.
    :param attack_types_combined: Combined classification scope, or None.
    :param target_column: Positional target column name.
    :param model_name: Configured classifier name.
    :param model: Unfitted or fitted classifier exposing its effective parameters.
    :param feature_set: Feature-set and hyperparameter-mode identity.
    :param input_feature_names: Ordered numeric schema before fitted preprocessing.
    :param model_feature_names: Ordered schema presented to the classifier.
    :param label_classes: Ordered classes represented by the fitted label encoder.
    :param transformer: Optional fitted or equivalently configured PCA transformer.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :param experiment_run: One-based repeated experiment run index.
    :param random_state: Active split and estimator fallback seed.
    :return: JSON-compatible artifact compatibility context.
    """

    if not source_files:  # Require original source provenance for model reuse.
        raise ValueError("Classifier artifact provenance requires original source files")
    input_feature_names = assert_predictive_feature_schema(input_feature_names, "model artifact input feature schema")
    model_feature_names = assert_predictive_feature_schema(model_feature_names, "model artifact predictive feature schema")
    run_index = validate_experiment_runs(experiment_run, "experiment_run")  # Validate artifact run metadata.
    source_metadata = []  # Accumulate ordered original-file metadata.
    for source_index, source_file in enumerate(source_files):
        source_path = Path(str(source_file)).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Classifier artifact source file is unavailable: {source_path}")
        source_stat = source_path.stat()
        source_metadata.append({"index": source_index, "path": str(source_path), "size": int(source_stat.st_size), "mtime_ns": int(source_stat.st_mtime_ns)})
    sklearn_module = sys.modules.get("sklearn")
    model_params = model.get_params(deep=True) if hasattr(model, "get_params") else {}
    transformer_metadata = None
    if transformer is not None:
        transformer_metadata = {
            "class": f"{transformer.__class__.__module__}.{transformer.__class__.__name__}",
            "params": normalize_metadata_for_json(transformer.get_params(deep=False) if hasattr(transformer, "get_params") else {}),
        }
    return {
        "artifact_type": "stacking_original_trained_classifier",
        "schema_version": 1,
        "training_data": "original_only",
        "experiment_run": run_index,  # Isolate fitted artifacts by repeated-run index.
        "dataset_path": str(Path(str(dataset_csv_path)).expanduser().resolve()),
        "source_files": source_metadata,
        "execution_mode": str(execution_mode_str),
        "attack_types": normalize_metadata_for_json(attack_types_combined),
        "target_column": str(target_column),
        "input_feature_names": [str(feature) for feature in input_feature_names],
        "model_feature_names": [str(feature) for feature in model_feature_names],
        "feature_set": str(feature_set),
        "hyperparameter_mode": "optimized" if hyperparameters_enabled else "default",
        "model_name": str(model_name),
        "model_class": f"{model.__class__.__module__}.{model.__class__.__name__}",
        "model_params": normalize_metadata_for_json(model_params),
        "scaler_class": f"{StandardScaler.__module__}.{StandardScaler.__name__}",
        "scaler_params": normalize_metadata_for_json(StandardScaler().get_params(deep=False)),
        "label_encoder_class": f"{LabelEncoder.__module__}.{LabelEncoder.__name__}",
        "label_classes": normalize_metadata_for_json(label_classes),
        "transformer": transformer_metadata,
        "pre_split_feature_removal": False,
        "test_size": 0.2,
        "random_state": int(random_state),  # Isolate fitted artifacts by active run seed.
        "stratified": True,
        "sklearn_version": str(getattr(sklearn_module, "__version__", "unknown")),
        "numpy_version": str(np.__version__),
    }


def describe_stacking_model_context_mismatch(
    result_entry,
    csv_path,
    metadata,
    context,
    *,
    LabelEncoder,
    PCA,
    Path,
    StandardScaler,
    hashlib,
    json,
    math,
    normalize_artifact_identity_value,
    normalize_metadata_for_json,
    parse_historical_feature_names,
    parse_persisted_experiment_run_value,
    resolve_canonical_dataset_identity,
    resolve_persisted_augmentation_ratio,
    resolve_persisted_data_augmentation_enabled,
    resolve_result_metric_float,
    stacking_model_context_matches_result,
):
    """
    Describe the first decisive incompatibility between one row and artifact context.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param metadata: Complete classifier companion metadata.
    :param context: Exact hashed artifact context.
    :return: Deterministic incompatibility reason, or None for an exact match.
    """

    if stacking_model_context_matches_result(result_entry, csv_path, metadata, context):  # Reuse authoritative strict comparison first.
        return None  # Report exact compatibility.
    if context.get("artifact_type") != "stacking_original_trained_classifier" or context.get("schema_version") != 1 or context.get("training_data") != "original_only":  # Compare supported bundle contract.
        return "artifact type, schema version, or training-data contract differs"  # Identify unsupported artifact contract.
    resolved_reference = Path(str(csv_path)).expanduser().resolve()  # Resolve active dataset reference.
    if context.get("dataset_path") != str(resolved_reference):  # Compare exact dataset path bound into artifact identity.
        return "dataset path differs"  # Identify cross-dataset metadata.
    execution_mode = str(result_entry.get("execution_mode", ""))  # Read row execution mode.
    if context.get("execution_mode") != execution_mode:  # Compare separate-versus-combined semantics.
        return "execution mode differs"  # Identify incompatible population construction.
    experiment_mode = str(result_entry.get("experiment_mode", "")).strip().lower()  # Read historical evaluation mode.
    augmentation_ratio = resolve_persisted_augmentation_ratio(experiment_mode, result_entry.get("augmentation_ratio"))  # Normalize historical ratio.
    augmentation_enabled = resolve_persisted_data_augmentation_enabled(experiment_mode, augmentation_ratio, result_entry.get("data_augmentation_enabled"))  # Resolve historical augmentation semantics.
    if experiment_mode == "original_only":  # Diagnose baseline population identity.
        expected_data_source = "Original Combined Files" if execution_mode == "combined_files" else "Original"  # Rebuild original-only source identity.
        if augmentation_enabled or augmentation_ratio != 0.0 or result_entry.get("data_source") != expected_data_source:  # Require coherent baseline metadata.
            return "experiment mode, data source, or augmentation semantics differ"  # Identify inconsistent baseline population.
    elif experiment_mode in ("original_plus_augmented", "original_training_augmented_testing"):  # Diagnose supported augmented-test identity.
        try:  # Parse ratio without accepting malformed augmented provenance.
            ratio_value = float(augmentation_ratio)  # Parse exact persisted ratio.
        except (TypeError, ValueError):  # Reject nonnumeric ratio evidence.
            return "augmentation ratio is invalid"  # Identify malformed augmented population evidence.
        expected_data_source = f"Augmented@{int(ratio_value * 100)}%{'_CombinedFiles' if execution_mode == 'combined_files' else ''}"  # Rebuild canonical augmented source identity.
        if not augmentation_enabled or not math.isfinite(ratio_value) or ratio_value <= 0.0 or result_entry.get("data_source") != expected_data_source:  # Require coherent augmented metadata.
            return "experiment mode, data source, or augmentation semantics differ"  # Identify inconsistent augmented population.
    else:
        return "experiment mode is unsupported"  # Identify unproven evaluation semantics.
    expected_dataset = resolve_canonical_dataset_identity(csv_path, execution_mode == "combined_files")  # Rebuild result dataset identity.
    if str(result_entry.get("dataset", "")).replace("\\", "/") != expected_dataset:  # Compare persisted result dataset.
        return "historical result dataset differs"  # Identify cross-dataset row.
    try:
        run_value = parse_persisted_experiment_run_value(result_entry.get("experiment_run"), "experiment_run")  # Normalize row run.
    except Exception:
        return "historical experiment run is invalid"  # Identify unusable run evidence.
    if context.get("experiment_run") != run_value:  # Compare exact repeated-run identity.
        return "experiment run differs"  # Identify cross-run candidate.
    if context.get("model_name") != str(result_entry.get("model_name", "")):  # Compare logical classifier identity.
        return "model name differs"  # Identify another classifier.
    expected_classifier_type = "Stacking" if context.get("model_name") == "StackingClassifier" else "Individual"  # Derive artifact classifier type.
    if str(result_entry.get("classifier_type", "")) != expected_classifier_type:  # Compare individual-versus-stacking identity.
        return "classifier type differs"  # Identify incompatible result kind.
    hyperparameter_label = str(result_entry.get("hyperparameter_mode", ""))  # Read persisted display mode.
    expected_mode = "optimized" if hyperparameter_label == "Optimized Hyperparameters" else "default" if hyperparameter_label == "Default Hyperparameters" else None  # Map established modes.
    expected_feature_set = f"{result_entry.get('feature_set')} - {hyperparameter_label}"  # Rebuild exported feature identity.
    if expected_mode is None or context.get("hyperparameter_mode") != expected_mode:  # Compare hyperparameter mode.
        return "hyperparameter mode differs"  # Identify parameter-mode mismatch.
    if context.get("feature_set") != expected_feature_set:  # Compare feature-set export identity.
        return "feature set differs"  # Identify another feature representation.
    model_class = str(result_entry.get("model", ""))  # Read historical concrete estimator class.
    if not model_class or str(context.get("model_class", "")).rsplit(".", 1)[-1] != model_class:  # Compare estimator implementation.
        return "model class differs"  # Identify wrapper or implementation drift.
    feature_names = parse_historical_feature_names(result_entry)  # Decode ordered historical model features.
    if feature_names is None:  # Require historical feature evidence.
        return "historical model feature order is unavailable"  # Identify absent schema.
    if context.get("model_feature_names") != feature_names:  # Compare ordered model schema.
        return "model feature order differs"  # Identify reordered or changed features.
    input_feature_names = context.get("input_feature_names")  # Read ordered scaler schema.
    if not isinstance(input_feature_names, list) or not input_feature_names or len(set(input_feature_names)) != len(input_feature_names):  # Require deterministic scaler inputs.
        return "input feature schema is missing or duplicated"  # Identify unusable input metadata.
    transformer_metadata = context.get("transformer")  # Read optional persisted transformer identity.
    if str(result_entry.get("feature_set", "")) == "PCA Components":  # Validate PCA result semantics.
        if not isinstance(transformer_metadata, dict) or transformer_metadata.get("class") != f"{PCA.__module__}.{PCA.__name__}" or not isinstance(transformer_metadata.get("params"), dict) or transformer_metadata["params"].get("n_components") != len(feature_names):  # Compare transformer class and output width.
            return "PCA transformer identity differs"  # Identify incompatible transformed schema.
    elif transformer_metadata is not None or any(feature not in input_feature_names for feature in feature_names):  # Validate named selection without transformer.
        return "transformer presence or selected-feature mapping differs"  # Identify incompatible preprocessing path.
    row_parameters = normalize_artifact_identity_value(result_entry.get("hyperparameters"))  # Decode effective historical parameters.
    if not isinstance(row_parameters, dict):  # Require parameter evidence.
        return "historical model parameters are unavailable"  # Identify absent effective configuration.
    row_parameters = dict(row_parameters)  # Isolate fitted audit metadata removal.
    row_parameters.pop("effective_training_configuration", None)  # Remove runtime audit state absent from artifact identity.
    if normalize_metadata_for_json(row_parameters) != context.get("model_params"):  # Compare exact estimator parameters.
        return "effective model parameters differ"  # Identify model configuration drift.
    attack_scope = normalize_artifact_identity_value(result_entry.get("attack_types_combined"))  # Decode historical class scope.
    if normalize_metadata_for_json(attack_scope) != context.get("attack_types"):  # Compare attack scope.
        return "attack scope differs"  # Identify another classification population.
    if context.get("scaler_class") != f"{StandardScaler.__module__}.{StandardScaler.__name__}" or context.get("scaler_params") != normalize_metadata_for_json(StandardScaler().get_params(deep=False)):  # Compare fitted scaler contract.
        return "scaler identity differs"  # Identify incompatible preprocessing.
    if context.get("label_encoder_class") != f"{LabelEncoder.__module__}.{LabelEncoder.__name__}" or not isinstance(context.get("label_classes"), list) or not context.get("label_classes"):  # Compare label encoder contract.
        return "label encoder identity or class order differs"  # Identify unusable label mapping.
    if context.get("pre_split_feature_removal") is not False or context.get("test_size") != 0.2 or context.get("stratified") is not True:  # Compare split semantics.
        return "train/test split semantics differ"  # Identify another evaluation partition contract.
    source_metadata = context.get("source_files")  # Read persisted source provenance.
    if not isinstance(source_metadata, list) or not source_metadata:  # Require ordered source evidence.
        return "source provenance is unavailable"  # Identify incomplete artifact context.
    for source_index, source_entry in enumerate(source_metadata):  # Inspect ordered source evidence.
        if not isinstance(source_entry, dict) or source_entry.get("index") != source_index:  # Require deterministic source order.
            return "source ordering differs"  # Identify malformed ordering.
        source_path = Path(str(source_entry.get("path", ""))).expanduser().resolve()  # Resolve persisted source path.
        if not source_path.is_file():  # Require source existence.
            return f"source artifact is missing: {source_path}"  # Identify absent scientific input.
        source_stat = source_path.stat()  # Read current source identity.
        if source_entry.get("size") != int(source_stat.st_size) or source_entry.get("mtime_ns") != int(source_stat.st_mtime_ns):  # Compare persisted source integrity fields.
            return f"source provenance differs: {source_path}"  # Identify altered source data.
    historical_train_count = resolve_result_metric_float(result_entry, "n_samples_train")  # Parse historical fitted population size.
    if historical_train_count is None or not historical_train_count.is_integer() or int(historical_train_count) != metadata.get("train_sample_count"):  # Compare fitted scaler population.
        return "training sample count differs"  # Identify another fitted population.
    expected_identity = hashlib.sha256(json.dumps(context, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()  # Recompute full metadata identity.
    if metadata.get("artifact_identity") != expected_identity:  # Compare metadata integrity.
        return "artifact identity digest differs"  # Identify tampered or partial metadata.
    return "one or more strict preprocessing, split, augmentation, or label-encoding dimensions differ"  # Preserve strict rejection for remaining validated dimensions.


def stacking_model_context_matches_result(
    result_entry,
    csv_path,
    metadata,
    context,
    *,
    LabelEncoder,
    PCA,
    Path,
    StandardScaler,
    hashlib,
    json,
    math,
    normalize_artifact_identity_value,
    normalize_metadata_for_json,
    parse_historical_feature_names,
    parse_persisted_experiment_run_value,
    resolve_canonical_dataset_identity,
    resolve_persisted_augmentation_ratio,
    resolve_persisted_data_augmentation_enabled,
    resolve_result_metric_float,
):
    """
    Return whether classifier metadata proves compatibility with one historical row.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param metadata: Complete classifier companion metadata.
    :param context: Exact hashed artifact context.
    :return: True only for a complete row-to-model identity match.
    """

    if context.get("artifact_type") != "stacking_original_trained_classifier" or context.get("schema_version") != 1 or context.get("training_data") != "original_only":  # Require the supported fitted-bundle contract.
        return False  # Reject legacy or non-original training artifacts.
    experiment_mode = str(result_entry.get("experiment_mode", "")).strip().lower()  # Read persisted evaluation mode.
    execution_mode = str(result_entry.get("execution_mode", ""))  # Read row execution mode.
    if execution_mode not in ("separate_files", "combined_files") or context.get("execution_mode") != execution_mode:  # Require a supported identical mode.
        return False  # Reject mode ambiguity.
    augmentation_ratio = resolve_persisted_augmentation_ratio(experiment_mode, result_entry.get("augmentation_ratio"))  # Normalize persisted augmentation metadata.
    augmentation_enabled = resolve_persisted_data_augmentation_enabled(experiment_mode, augmentation_ratio, result_entry.get("data_augmentation_enabled"))  # Resolve evaluation population semantics.
    if experiment_mode == "original_only":  # Validate baseline rows against original-trained artifact semantics.
        expected_data_source = "Original Combined Files" if execution_mode == "combined_files" else "Original"  # Rebuild canonical baseline source label.
        if augmentation_enabled or augmentation_ratio != 0.0 or result_entry.get("data_source") != expected_data_source:  # Reject inconsistent baseline metadata.
            return False  # Preserve exact evaluation-mode identity.
    elif experiment_mode in ("original_plus_augmented", "original_training_augmented_testing"):  # Validate supported augmented-test rows that reuse original-trained models.
        try:  # Parse exact persisted ratio for canonical augmented source identity.
            ratio_value = float(augmentation_ratio)  # Convert numeric ratio metadata.
        except (TypeError, ValueError):
            return False  # Reject absent or malformed ratio identity.
        expected_data_source = f"Augmented@{int(ratio_value * 100)}%{'_CombinedFiles' if execution_mode == 'combined_files' else ''}"  # Rebuild canonical augmented source label.
        if not augmentation_enabled or not math.isfinite(ratio_value) or ratio_value <= 0.0 or result_entry.get("data_source") != expected_data_source:  # Require coherent augmented evaluation metadata.
            return False  # Reject a malformed shared-model association.
    else:
        return False  # Reject unsupported experiment modes.
    expected_dataset = resolve_canonical_dataset_identity(csv_path, execution_mode == "combined_files")  # Rebuild production row dataset identity.
    if str(result_entry.get("dataset", "")).replace("\\", "/") != expected_dataset:  # Bind the result row to the active reference.
        return False  # Reject cross-dataset rows.
    source_metadata = context.get("source_files")  # Read ordered source-file provenance bound into artifact identity.
    if not isinstance(source_metadata, list) or not source_metadata:  # Require complete source provenance.
        return False  # Reject context without an evaluated dataset population.
    resolved_reference = Path(str(csv_path)).expanduser().resolve()  # Resolve active result-family reference.
    if context.get("dataset_path") != str(resolved_reference):  # Bind artifact context to exact active dataset reference.
        return False  # Reject metadata copied from another result family.
    for source_index, source_entry in enumerate(source_metadata):  # Validate ordered source identities without loading dataset contents.
        if not isinstance(source_entry, dict) or source_entry.get("index") != source_index:  # Require exact persisted ordering.
            return False  # Reject reordered or malformed provenance.
        source_path = Path(str(source_entry.get("path", ""))).expanduser().resolve()  # Resolve persisted source location.
        if not source_path.is_file():  # Require referenced source artifact to remain present.
            return False  # Reject stale provenance.
        source_stat = source_path.stat()  # Read current source integrity properties.
        if source_entry.get("size") != int(source_stat.st_size) or source_entry.get("mtime_ns") != int(source_stat.st_mtime_ns):  # Require unchanged source identity.
            return False  # Reject model metadata bound to altered source data.
        if execution_mode == "separate_files" and (len(source_metadata) != 1 or source_path != resolved_reference):  # Bind single-file artifacts to exact active source.
            return False  # Reject another file's artifact.
        if execution_mode == "combined_files" and resolved_reference not in source_path.parents:  # Keep combined sources inside exact active dataset directory.
            return False  # Reject cross-directory source provenance.
    expected_scaler_class = f"{StandardScaler.__module__}.{StandardScaler.__name__}"  # Rebuild production scaler class identity.
    expected_scaler_params = normalize_metadata_for_json(StandardScaler().get_params(deep=False))  # Rebuild production scaler configuration.
    expected_label_encoder_class = f"{LabelEncoder.__module__}.{LabelEncoder.__name__}"  # Rebuild production label-mapping class identity.
    if context.get("scaler_class") != expected_scaler_class or context.get("scaler_params") != expected_scaler_params or context.get("label_encoder_class") != expected_label_encoder_class:  # Require production preprocessing contracts.
        return False  # Reject incompatible preprocessing metadata.
    input_feature_names = context.get("input_feature_names")  # Read ordered scaler input schema.
    label_classes = context.get("label_classes")  # Read persisted original-label order.
    if not isinstance(input_feature_names, list) or not input_feature_names or len(set(input_feature_names)) != len(input_feature_names):  # Require deterministic unique input columns.
        return False  # Reject ambiguous scaler input order.
    if not isinstance(label_classes, list) or not label_classes or len({json.dumps(value, sort_keys=True) for value in label_classes}) != len(label_classes):  # Require deterministic unique class metadata.
        return False  # Reject ambiguous label mapping.
    if context.get("pre_split_feature_removal") is not False or context.get("test_size") != 0.2 or context.get("stratified") is not True:  # Require established production split semantics.
        return False  # Reject another evaluation population contract.
    run_value = parse_persisted_experiment_run_value(result_entry.get("experiment_run"), "experiment_run")  # Normalize historical run metadata.
    if context.get("experiment_run") != run_value:  # Require exact repeated-run identity.
        return False  # Reject a model from another run.
    attack_scope = normalize_artifact_identity_value(result_entry.get("attack_types_combined"))  # Decode persisted classification scope.
    if normalize_metadata_for_json(attack_scope) != context.get("attack_types"):  # Require identical attack scope.
        return False  # Reject another combined population.
    feature_names = parse_historical_feature_names(result_entry)  # Recover exact classifier feature order.
    if feature_names is None or context.get("model_feature_names") != feature_names:  # Require ordered schema identity.
        return False  # Reject missing or reordered features.
    transformer_metadata = context.get("transformer")  # Read optional feature transformer identity.
    if str(result_entry.get("feature_set", "")) == "PCA Components":  # Require exact PCA preprocessing for PCA result rows.
        expected_transformer_class = f"{PCA.__module__}.{PCA.__name__}"  # Rebuild production PCA class identity.
        if not isinstance(transformer_metadata, dict) or transformer_metadata.get("class") != expected_transformer_class or not isinstance(transformer_metadata.get("params"), dict) or transformer_metadata["params"].get("n_components") != len(feature_names):  # Require matching PCA output width and configuration.
            return False  # Reject missing or incompatible PCA provenance.
    elif transformer_metadata is not None or any(feature not in input_feature_names for feature in feature_names):  # Require direct named feature selection for non-PCA rows.
        return False  # Reject unexpected transforms or absent model inputs.
    historical_feature_count = resolve_result_metric_float(result_entry, "n_features")  # Parse persisted model feature width.
    historical_train_count = resolve_result_metric_float(result_entry, "n_samples_train")  # Parse persisted training population size.
    if historical_feature_count is None or historical_train_count is None or not historical_feature_count.is_integer() or not historical_train_count.is_integer() or int(historical_feature_count) != len(feature_names) or int(historical_train_count) != metadata.get("train_sample_count"):  # Require feature and fitted-scaler population evidence.
        return False  # Reject incompatible historical dimensions.
    hyperparameter_label = str(result_entry.get("hyperparameter_mode", ""))  # Read persisted display label.
    expected_mode = "optimized" if hyperparameter_label == "Optimized Hyperparameters" else "default" if hyperparameter_label == "Default Hyperparameters" else None  # Map only established labels.
    expected_feature_set = f"{result_entry.get('feature_set')} - {hyperparameter_label}"  # Rebuild exact export slot.
    if expected_mode is None or context.get("hyperparameter_mode") != expected_mode or context.get("feature_set") != expected_feature_set:  # Require identical feature and parameter modes.
        return False  # Reject a different experiment combination.
    if context.get("model_name") != str(result_entry.get("model_name", "")):  # Require configured classifier identity.
        return False  # Reject a different classifier.
    model_class = str(result_entry.get("model", ""))  # Read persisted concrete estimator class.
    if not model_class or str(context.get("model_class", "")).rsplit(".", 1)[-1] != model_class:  # Require matching concrete class.
        return False  # Reject wrapper or implementation differences.
    classifier_type = str(result_entry.get("classifier_type", ""))  # Read individual-versus-stacking identity.
    expected_classifier_type = "Stacking" if context.get("model_name") == "StackingClassifier" else "Individual"  # Derive artifact classifier type.
    if classifier_type != expected_classifier_type:  # Prevent individual and ensemble cross-association.
        return False  # Reject classifier-type mismatch.
    row_parameters = normalize_artifact_identity_value(result_entry.get("hyperparameters"))  # Decode effective persisted parameters.
    if not isinstance(row_parameters, dict):  # Require exact effective parameter evidence.
        return False  # Reject missing historical parameters.
    row_parameters = dict(row_parameters)  # Isolate optional fitted audit metadata.
    row_parameters.pop("effective_training_configuration", None)  # Remove fitted runtime audit state absent from the artifact hash.
    if normalize_metadata_for_json(row_parameters) != context.get("model_params"):  # Require identical effective estimator configuration.
        return False  # Reject parameter drift.
    expected_identity = hashlib.sha256(json.dumps(context, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()  # Recompute the full context identity.
    if metadata.get("artifact_identity") != expected_identity:  # Require companion identity integrity before inference.
        return False  # Reject metadata tampering or partial migration.
    return True  # Accept only a complete persisted identity match.
