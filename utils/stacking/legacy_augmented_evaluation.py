"""Evaluate sampled augmented rows against persisted original-trained models."""

from utils.stacking import run_eta
from utils.stacking.cache_identity import bind_task_models, select_result
from utils.stacking.classifier_result_reporting import EvaluationState
from collections.abc import Callable
from typing import Any, Protocol

from utils.stacking.dataset_evaluation_plan import DatasetEvaluationPlan, DatasetProvenance


class LegacyAugmentedEvaluationRuntime(Protocol):
    """Collaborators supplied by the public Stacking entry point."""

    BackgroundColors: Any
    LSTMSequenceMetadataError: Any
    Style: Any
    build_classifier_result_entry: Callable[..., Any]
    build_filename_safe_dataset_identity: Callable[..., Any]
    build_resume_cache_key: Callable[..., Any]
    build_runtime_phase_fields: Callable[..., Any]
    build_stacking_model_artifact_context: Callable[..., Any]
    build_telegram_combination_header: Callable[..., Any]
    evaluate_individual_classifier: Callable[..., Any]
    evaluate_on_dataset: Callable[..., Any]
    evaluate_stacking_classifier: Callable[..., Any]
    gc: Any
    generate_experiment_id: Callable[..., Any]
    get_current_experiment_run: Callable[..., Any]
    hpo_compatible_pca: Callable[..., Any]
    is_lstm_classifier_name: Callable[..., Any]
    load_existing_model_if_available: Callable[..., Any]
    math: Any
    notify_new_best_result_if_applicable: Callable[..., Any]
    np: Any
    os: Any
    pd: Any
    persist_cache_result_entry: Callable[..., Any]
    persist_per_run_confusion_matrix_artifacts_safely: Callable[..., Any]
    recover_cached_individual_classifier_result: Callable[..., Any]
    resolve_canonical_dataset_identity: Callable[..., Any]
    sanitize_feature_name: Callable[..., Any]
    serialize_effective_estimator_parameters: Callable[..., Any]
    time: Any


def _select_augmented_feature_columns(
    pca_input_feature_names: list[str],
    pca_n_components: int | None,
    plan: DatasetEvaluationPlan,
    *,
    sanitize_feature_name: Callable[[Any], str],
) -> dict[str, list[str]]:
    """Translate planned modes into the ordered columns expected by saved artifacts."""
    feature_lookup = {sanitize_feature_name(feature): str(feature) for feature in pca_input_feature_names}
    explicit_features = plan.feature_sets_config.get("explicit_features", []) or []
    return {
        "Full Features": list(pca_input_feature_names),
        "Explicit Features": list(
            dict.fromkeys(
                feature_lookup[sanitize_feature_name(feature)]
                for feature in explicit_features
                if sanitize_feature_name(feature) in feature_lookup
            )
        ),
        "GA Features": [
            feature_lookup[sanitize_feature_name(feature)]
            for feature in plan.ga_selected_features or []
            if sanitize_feature_name(feature) in feature_lookup
        ],
        "PCA Components": [
            f"PC{index + 1}" for index in range(min(int(pca_n_components or 0), len(pca_input_feature_names)))
        ],
        "RFE Features": [
            feature_lookup[sanitize_feature_name(feature)]
            for feature in plan.rfe_selected_features or []
            if sanitize_feature_name(feature) in feature_lookup
        ],
        "Extra Trees Features": [
            feature_lookup[sanitize_feature_name(feature)]
            for feature in plan.extra_trees_selected_features or []
            if sanitize_feature_name(feature) in feature_lookup
        ],
    }


def _publish_augmented_result(
    result_entry: dict,
    y_augmented,
    metrics,
    artifact_bundle: dict,
    effective_cache_ref,
    cache_dict: dict,
    config: dict,
    *,
    _runtime: LegacyAugmentedEvaluationRuntime,
) -> None:
    """Persist the result and matrix evidence before notifying observers."""
    _runtime.persist_cache_result_entry(effective_cache_ref, result_entry, cache_dict, config=config)
    _runtime.persist_per_run_confusion_matrix_artifacts_safely(
        result_entry,
        y_augmented,
        metrics[7],
        artifact_bundle["label_encoder"].classes_,
        effective_cache_ref,
        config,
    )  # Persist all four per-run matrices from the existing loaded-model prediction vector.
    _runtime.notify_new_best_result_if_applicable(
        result_entry,
        y_augmented,
        metrics[7],
        artifact_bundle["label_encoder"].classes_,
        effective_cache_ref,
        config,
        # Persist exact loaded-model evidence only after durable cache and authoritative new-best
        # comparison.
    )


def evaluate_legacy_augmented_data(
    file,
    df,
    owned_augmented_training,
    feature_names,
    pca_n_components,
    plan: DatasetEvaluationPlan,
    base_models,
    individual_models,
    stacking_model,
    augmentation_ratio,
    data_source_label,
    experiment_id,
    experiment_mode,
    hyperparams_map,
    execution_mode_str,
    attack_types_combined,
    config: dict,
    cache_ref_file,
    effective_cache_ref,
    hyperparameters_enabled,
    provenance: DatasetProvenance,
    cache_dict,
    grid_progress,
    progress_bar,
    total_steps,
    current_combination,
    all_results,
    *,
    pending_run_duration_tasks=None,
    _runtime: LegacyAugmentedEvaluationRuntime,
) -> dict:
    """Load original-only artifacts and publish results in the selected grid order."""
    df_augmented_for_training = owned_augmented_training.pop()
    pca_input_feature_names = provenance.numeric_columns
    if df_augmented_for_training is None or augmentation_ratio is None:
        raise ValueError("Augmented testing requires sampled augmented data and an augmentation ratio")
    augmented_features = df_augmented_for_training.iloc[:, :-1].select_dtypes(include=_runtime.np.number)
    missing_augmented_features = [
        feature for feature in pca_input_feature_names if feature not in augmented_features.columns
    ]
    if missing_augmented_features:
        raise ValueError(f"Augmented testing data is missing original feature columns: {missing_augmented_features}")
    X_augmented_original_schema = augmented_features[pca_input_feature_names].to_numpy(copy=False)
    y_augmented_raw = df_augmented_for_training.iloc[:, -1].to_numpy(copy=False)
    expected_label_classes = _runtime.np.unique(df.iloc[:, -1].to_numpy(copy=False)).tolist()
    original_train_count = int(provenance.sample_count - _runtime.math.ceil(provenance.sample_count * 0.2))
    selected_features_by_mode = _select_augmented_feature_columns(
        pca_input_feature_names, pca_n_components, plan, sanitize_feature_name=_runtime.sanitize_feature_name
    )
    dataset_name = (
        _runtime.build_filename_safe_dataset_identity(_runtime.resolve_canonical_dataset_identity(str(file), True))
        if execution_mode_str == "combined_files"
        else _runtime.os.path.basename(_runtime.os.path.dirname(file))
    )
    evaluation_models = list(individual_models.items()) + (
        [('StackingClassifier', stacking_model)] if plan.stacking_enabled else []
    )
    pending = run_eta.sequential_pending(_runtime, pending_run_duration_tasks)
    planned = {row["global_id"]: row for row in pending_run_duration_tasks or []}
    for name in plan.feature_mode_names:
        subset_feature_names = selected_features_by_mode[name]
        expected_transformer = (
            _runtime.hpo_compatible_pca(len(subset_feature_names), config) if name == "PCA Components" else None
        )
        for model_name, model_prototype in evaluation_models:
            if _runtime.is_lstm_classifier_name(model_name):
                raise _runtime.LSTMSequenceMetadataError(
                    "Augmented LSTM testing is unsupported in the current persisted-model row-batch path:"
                    " missing sequence-level augmented artifact flow with source_file and row_order metadata"
                )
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
            task = {
                "dataset": file,
                "experiment_run": _runtime.get_current_experiment_run(config),
                "feature_set": name,
                "classifier_name": model_name,
                "hyperparameters_enabled": hyperparameters_enabled,
                "expected_n_features": len(subset_feature_names),
                "expected_feature_names": subset_feature_names,
                "expected_n_samples_train": original_train_count,
                "expected_n_samples_test": len(y_augmented_raw),
            }
            bind_task_models(
                [task],
                {hyperparameters_enabled: {model_name: model_prototype}},
                _runtime.serialize_effective_estimator_parameters,
            )
            candidate = select_result(cache_dict, key, task)
            display = dict(
                planned.get(current_combination, {}),
                feature_local_position=current_combination,
                feature_local_total=total_steps,
            )
            with run_eta.experiment_progress(_runtime, display, pending):
                recovered, current_combination = _runtime.recover_cached_individual_classifier_result(
                    {key: candidate} if candidate is not None else {},
                    execution_mode_str,
                    data_source_label,
                    experiment_mode,
                    augmentation_ratio,
                    attack_types_combined,
                    name,
                    model_name,
                    all_results,
                    current_combination,
                    total_steps,
                    progress_bar,
                    hyperparameters_enabled=hyperparameters_enabled,
                    expected_n_features=len(subset_feature_names),
                    expected_feature_names=subset_feature_names,
                    expected_n_samples_train=original_train_count,
                    expected_n_samples_test=len(y_augmented_raw),
                    pending_run_duration_tasks=pending_run_duration_tasks,
                )
            if recovered:
                continue
            combination_header = _runtime.build_telegram_combination_header(
                name,
                model_name,
                augmentation_ratio,
                hyperparameters_enabled,
                experiment_run=_runtime.get_current_experiment_run(config),
            )  # Build the exact augmented-test combination label
            progress_bar.set_description(
                combination_header
            )  # Display the exact augmented-test combination being evaluated.
            artifact_feature_set = (
                f"{name} - {'Optimized Hyperparameters' if hyperparameters_enabled else 'Default Hyperparameters'}"
            )
            artifact_context = _runtime.build_stacking_model_artifact_context(
                file,
                provenance.source_files,
                execution_mode_str,
                attack_types_combined,
                provenance.target_column,
                model_name,
                model_prototype,
                artifact_feature_set,
                pca_input_feature_names,
                subset_feature_names,
                expected_label_classes,
                expected_transformer,
                hyperparameters_enabled,
                _runtime.get_current_experiment_run(config),
                config.get("evaluation", {}).get("random_state", 42),
            )  # Build run-specific artifact identity for augmented evaluation.
            artifact_bundle, rejection_reason = _runtime.load_existing_model_if_available(
                model_name, file, dataset_name, artifact_feature_set, artifact_context, config=config
            )
            if artifact_bundle is None:
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Retraining"
                    f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.BackgroundColors.YELLOW} on"
                    f" original data only because {rejection_reason}.{_runtime.Style.RESET_ALL}"
                )
                _runtime.evaluate_on_dataset(
                    file,
                    df,
                    feature_names,
                    plan.ga_selected_features,
                    pca_n_components,
                    plan.rfe_selected_features,
                    base_models,
                    data_source_label="Original",
                    hyperparams_map=hyperparams_map,
                    experiment_id=_runtime.generate_experiment_id(file, "original_only"),
                    experiment_mode="original_only",
                    augmentation_ratio=None,
                    execution_mode_str=execution_mode_str,
                    attack_types_combined=attack_types_combined,
                    config=config,
                    cache_ref_file=cache_ref_file,
                    hyperparameters_enabled=hyperparameters_enabled,
                    source_files=provenance.source_files,
                    artifact_recovery_target=(name, model_name),
                    extra_trees_selected_features=plan.extra_trees_selected_features,
                )
                _runtime.gc.collect()
                artifact_bundle, rejection_reason = _runtime.load_existing_model_if_available(
                    model_name, file, dataset_name, artifact_feature_set, artifact_context, config=config
                )
                if artifact_bundle is None:
                    raise RuntimeError(
                        f"Original-only artifact recovery failed for {name} - {model_name}: {rejection_reason}"
                    )
            loaded_model = artifact_bundle["model"]
            preprocessing_started_at = (
                _runtime.time.perf_counter()
            )  # Start augmented preprocessing timer for scaling and optional PCA transformation.
            X_augmented_scaled = _runtime.np.asarray(artifact_bundle["scaler"].transform(X_augmented_original_schema))
            if artifact_bundle["transformer"] is not None:
                X_augmented_model = _runtime.np.asarray(artifact_bundle["transformer"].transform(X_augmented_scaled))
            else:
                model_feature_indices = [
                    artifact_bundle["input_feature_names"].index(feature)
                    for feature in artifact_bundle["model_feature_names"]
                ]
                X_augmented_model = X_augmented_scaled[:, model_feature_indices]
            y_augmented = _runtime.np.asarray(
                artifact_bundle["label_encoder"].transform(y_augmented_raw), dtype=_runtime.np.int64
            )
            X_augmented_df = _runtime.pd.DataFrame(X_augmented_model, columns=subset_feature_names)
            preprocessing_time_s = (
                _runtime.time.perf_counter() - preprocessing_started_at
            )  # Stop augmented preprocessing timer before model prediction.
            training_ram_stats = EvaluationState()
            with run_eta.experiment_progress(_runtime, display, pending):
                if model_name == "StackingClassifier":
                    metrics = _runtime.evaluate_stacking_classifier(
                        loaded_model,
                        None,
                        None,
                        X_augmented_df,
                        y_augmented,
                        config=config,
                        training_ram_stats=training_ram_stats,
                        fit_model=False,
                        notification_context=combination_header,
                        feature_set=name,
                        hyperparameters_enabled=hyperparameters_enabled,
                        augmentation_ratio=augmentation_ratio,
                        local_combination_index=current_combination,
                        local_combination_total=total_steps,
                        class_labels=artifact_bundle["label_encoder"].classes_,
                    )  # Report persisted stacking evaluation with fitted encoder order.
                    classifier_type = "Stacking"
                else:
                    metrics = _runtime.evaluate_individual_classifier(
                        loaded_model,
                        model_name,
                        None,
                        None,
                        X_augmented_model,
                        y_augmented,
                        file,
                        artifact_bundle["scaler"],
                        subset_feature_names,
                        artifact_feature_set,
                        config=config,
                        training_ram_stats=training_ram_stats,
                        fit_model=False,
                        notification_context=combination_header,
                        hyperparameters_enabled=hyperparameters_enabled,
                        augmentation_ratio=augmentation_ratio,
                        local_combination_index=current_combination,
                        local_combination_total=total_steps,
                        class_labels=artifact_bundle["label_encoder"].classes_,
                    )  # Report persisted individual evaluation with fitted encoder order.
                    classifier_type = "Individual"
            phase_runtime_fields = _runtime.build_runtime_phase_fields(
                config,
                name,
                model_name,
                bool(hyperparameters_enabled),
                preprocessing_time_s,
                training_ram_stats,
            )  # Build phase runtime fields before immediate cache persistence.
            result_entry = _runtime.build_classifier_result_entry(
                loaded_model.__class__.__name__,
                file,
                execution_mode_str,
                attack_types_combined,
                name,
                classifier_type,
                model_name,
                data_source_label,
                experiment_id,
                experiment_mode,
                augmentation_ratio,
                len(subset_feature_names),
                original_train_count,
                len(y_augmented),
                metrics,
                subset_feature_names,
                hyperparams_map=hyperparams_map,
                hyperparameters_enabled=hyperparameters_enabled,
                effective_hyperparameters=_runtime.serialize_effective_estimator_parameters(loaded_model),
                experiment_run=_runtime.get_current_experiment_run(config),
                phase_runtime_fields=phase_runtime_fields,
            )  # Persist the active run on augmented result rows.
            result_entry["exported_model_filename"] = artifact_bundle[
                "exported_model_filename"
            ]  # Reference the exact validated original-trained artifact used by this new augmented evaluation.
            _publish_augmented_result(
                result_entry,
                y_augmented,
                metrics,
                artifact_bundle,
                effective_cache_ref,
                cache_dict,
                config,
                _runtime=_runtime,
            )
            run_eta.remove_eta_pending_run_experiment_task(pending_run_duration_tasks, current_combination)
            training_ram_stats.publish()
            all_results[(name, model_name)] = result_entry
            progress_bar.update(1)
            current_combination += 1
            del (
                loaded_model,
                artifact_bundle,
                artifact_context,
                X_augmented_scaled,
                X_augmented_model,
                X_augmented_df,
                y_augmented,
                metrics,
                training_ram_stats,
            )
            _runtime.gc.collect()
    if grid_progress is None:
        progress_bar.close()
    else:
        grid_progress["current_combination"] = current_combination
    del X_augmented_original_schema, y_augmented_raw, augmented_features, df_augmented_for_training
    _runtime.gc.collect()
    return all_results
