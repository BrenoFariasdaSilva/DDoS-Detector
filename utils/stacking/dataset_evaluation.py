"""Dataset evaluation implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from utils.stacking.extra_trees_resolution import ranking_scope
from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from typing import Any, Protocol

from utils.stacking.dataset_evaluation_plan import (
    describe_dataset_provenance,
    forecast_pending_evaluation,
    prepare_feature_plan,
)
from utils.stacking.dataset_training_data import FeatureSourceOwner, prepare_dataset_training_data
from utils.stacking.legacy_augmented_evaluation import evaluate_legacy_augmented_data


def iterate_feature_sets_sequentially(
    feature_source_arrays,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    file,
    feature_sets_config,
    config,
    scaler=None,
    source_files=None,
    pca_cache_context=None,
    pca_input_feature_names=None,
    target_feature_mode=None,
    pca_fit_row_count=None,
    *,
    _runtime,
):
    """
    Yield feature-set matrices one at a time.

    :param feature_source_arrays: Mutable holder containing the full scaled train/test source matrices.
    :param feature_names: Complete ordered feature-name list.
    :param ga_selected_features: GA-selected feature list or None.
    :param pca_n_components: PCA component count or None.
    :param rfe_selected_features: RFE-selected feature list or None.
    :param extra_trees_selected_features: Extra Trees-selected feature list or None.
    :param file: Dataset path used for PCA artifact loading.
    :param feature_sets_config: Feature-set strategy configuration.
    :param config: Runtime configuration dictionary.
    :param scaler: Fitted scaler that produced the full scaled source matrices.
    :param source_files: Ordered source files used to build this evaluation dataset.
    :param pca_cache_context: Split and experiment identity used for PCA cache validation.
    :param pca_input_feature_names: Exact ordered numeric feature names consumed by PCA.
    :param target_feature_mode: Optional sole feature mode required by the caller.
    :param pca_fit_row_count: Number of leading original training rows used to fit PCA, or None to use every row.
    :return: Iterator yielding feature-set matrices, names, and fitted feature transformer.
    """

    if config is None:  # Use global configuration when no explicit configuration is supplied.
        config = _runtime.CONFIG  # Assign global configuration reference.
    if feature_sets_config is None:  # Use an empty feature-set configuration when absent.
        feature_sets_config = {}  # Assign empty configuration mapping.

    feature_names = _runtime.assert_predictive_feature_schema(
        feature_names,
        "iterate_feature_sets_sequentially source",
        expected_width=feature_source_arrays["X_train_scaled"].shape[1],
    )  # Validate source matrix before any feature selection.
    explicit_features = (
        feature_sets_config.get("explicit_features", []) or []
    )  # Retrieve optional explicit feature list.
    use_full = feature_sets_config.get("use_full", True)  # Resolve full-feature strategy toggle.
    use_ga = feature_sets_config.get("use_ga", True)  # Resolve GA strategy toggle.
    use_pca = feature_sets_config.get("use_pca", True)  # Resolve PCA strategy toggle.
    use_rfe = feature_sets_config.get("use_rfe", True)  # Resolve RFE strategy toggle.
    use_extra_trees = feature_sets_config.get("use_extra_trees", True)  # Resolve Extra Trees strategy toggle.
    feature_signatures: set[tuple[str, Any]] = set()  # Track semantic feature-set identities for duplicate suppression.
    pending_mode_count = len(
        _runtime.list_grid_feature_modes(
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
            feature_names,
            config=config,
        )
    )  # Count modes to decide whether source matrices are still needed after Full Features.
    X_train_rfe = None  # Reserve the RFE training subset for use after PCA evaluation.
    X_test_rfe = None  # Reserve the RFE testing subset for use after PCA evaluation.
    rfe_actual_features = []  # Preserve the resolved RFE feature order beside the staged matrices.
    rfe_materialized = False  # Record whether RFE no longer depends on the full source matrices.
    pca_evaluation_arrays = None  # Track PCA memmap ownership through classifier evaluation.
    rfe_evaluation_arrays = None  # Track RFE memmap ownership through classifier evaluation.
    ga_evaluation_arrays = None  # Track GA memmap ownership through target-only evaluation.
    extra_trees_evaluation_arrays = None  # Track Extra Trees memmap ownership through target-only evaluation.

    if (
        target_feature_mode is not None and target_feature_mode != "Full Features"
    ):  # Spill full matrices before the sole selected subset is materialized.
        _runtime.maybe_spill_feature_source_arrays(
            feature_source_arrays, file, config=config
        )  # Replace full source matrices with memmaps.

    if use_full and target_feature_mode in (
        None,
        "Full Features",
    ):  # Yield full features when the caller requires them.
        full_signature = (
            "features",
            tuple(sorted(_runtime.sanitize_feature_name(feature) for feature in feature_names)),
        )  # Build full-feature identity.
        feature_signatures.add(full_signature)  # Register full-feature identity before optional modes.
        yield "Full Features", feature_source_arrays["X_train_scaled"], feature_source_arrays[
            "X_test_scaled"
        ], feature_names, None  # Yield full-feature matrices without copying.
        if (
            pending_mode_count > 1 and target_feature_mode is None
        ):  # Spill only when later modes require the full source matrices.
            _runtime.maybe_spill_feature_source_arrays(
                feature_source_arrays, file, config=config
            )  # Replace large in-memory full matrices with disk-backed memmaps when configured.
    elif (
        not use_full and pending_mode_count and target_feature_mode is None
    ):  # Spill source matrices before unrestricted subset materialization.
        _runtime.maybe_spill_feature_source_arrays(feature_source_arrays, file, config=config)  # Spill source matrices.

    if explicit_features and target_feature_mode in (
        None,
        "Explicit Features",
    ):  # Resolve explicit features only when required.
        feature_names_list = list(feature_names)  # Normalize feature names for positional lookup.
        sanitized_col_map = {
            _runtime.sanitize_feature_name(column): column for column in feature_names_list
        }  # Build sanitized feature lookup.
        valid_explicit = []  # Accumulate valid explicit features in requested order.
        missing_explicit = []  # Accumulate explicit features absent from the dataset.
        seen_sanitized = set()  # Track already emitted sanitized feature names.
        for explicit_feature in explicit_features:  # Iterate requested explicit features.
            sanitized_feature = _runtime.sanitize_feature_name(
                explicit_feature
            )  # Normalize explicit feature name for lookup.
            if (
                sanitized_feature in sanitized_col_map and sanitized_feature not in seen_sanitized
            ):  # Verify the feature is present and not duplicated.
                valid_explicit.append(sanitized_col_map[sanitized_feature])  # Add the original dataset column name.
                seen_sanitized.add(sanitized_feature)  # Mark sanitized feature as emitted.
            elif sanitized_feature not in sanitized_col_map:  # Detect requested features absent from the dataset.
                missing_explicit.append(explicit_feature)  # Store missing explicit feature name.
        if missing_explicit and not valid_explicit:  # Preserve existing explicit-feature failure behavior.
            raise ValueError(
                f"Explicit features not found in dataset columns: {missing_explicit}"
            )  # Raise when every explicit feature is absent.
        if missing_explicit and valid_explicit:  # Report partial explicit-feature mismatch.
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Explicit feature(s) not found in dataset columns and will"
                f" be skipped: {_runtime.BackgroundColors.CYAN}{missing_explicit}{_runtime.Style.RESET_ALL}"
            )  # Log missing explicit features.
            print(
                f"{_runtime.BackgroundColors.GREEN}Proceeding with"
                f" {_runtime.BackgroundColors.CYAN}{len(valid_explicit)}{_runtime.BackgroundColors.GREEN} valid"
                f" explicit feature(s): {_runtime.BackgroundColors.CYAN}{valid_explicit}{_runtime.Style.RESET_ALL}"
            )  # Log valid explicit features.
        if valid_explicit:  # Yield explicit mode only when at least one feature is valid.
            explicit_signature = (
                "features",
                tuple(sorted(_runtime.sanitize_feature_name(feature) for feature in valid_explicit)),
            )  # Build explicit feature identity.
            if explicit_signature not in feature_signatures:  # Suppress duplicate explicit mode.
                X_train_explicit, explicit_actual_features = _runtime.get_feature_subset(
                    feature_source_arrays["X_train_scaled"], valid_explicit, feature_names
                )  # Materialize explicit training subset for this mode.
                X_test_explicit, _ = _runtime.get_feature_subset(
                    feature_source_arrays["X_test_scaled"], valid_explicit, feature_names
                )  # Materialize explicit test subset for this mode.
                feature_signatures.add(explicit_signature)  # Register explicit feature identity.
                try:
                    # Yield explicit feature matrices.
                    yield "Explicit Features", X_train_explicit, X_test_explicit, explicit_actual_features, None
                finally:
                    del (
                        X_train_explicit,
                        X_test_explicit,
                    )  # Release explicit subset arrays after caller finishes or aborts this mode.
                    _runtime.gc.collect()  # Reclaim explicit subset memory before the next feature mode.
            else:  # Report duplicate explicit mode suppression.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Explicit Features skipped because it is equivalent to"
                    f" an existing feature-set mode.{_runtime.Style.RESET_ALL}"
                )  # Log duplicate explicit mode.

    if use_extra_trees and target_feature_mode in (
        None,
        "Extra Trees Features",
    ):  # Resolve Extra Trees features only when required.
        X_train_extra_trees, extra_trees_actual_features = _runtime.get_feature_subset(
            feature_source_arrays["X_train_scaled"], extra_trees_selected_features, feature_names
        )  # Materialize Extra Trees training subset for this mode.
        X_test_extra_trees, _ = _runtime.get_feature_subset(
            feature_source_arrays["X_test_scaled"], extra_trees_selected_features, feature_names
        )  # Materialize Extra Trees test subset for this mode.
        if (
            X_train_extra_trees is not None and X_train_extra_trees.shape[1] > 0
        ):  # Yield Extra Trees only when at least one feature exists.
            extra_trees_signature = (
                "features",
                tuple(sorted(_runtime.sanitize_feature_name(feature) for feature in extra_trees_actual_features)),
            )  # Build Extra Trees feature identity.
            if extra_trees_signature not in feature_signatures:  # Suppress duplicate Extra Trees mode.
                feature_signatures.add(extra_trees_signature)  # Register Extra Trees feature identity.
                try:
                    if (
                        target_feature_mode == "Extra Trees Features"
                    ):  # Release full source before sole Extra Trees evaluation.
                        extra_trees_evaluation_arrays = {
                            "X_train_scaled": X_train_extra_trees,
                            "X_test_scaled": X_test_extra_trees,
                            "spilled_to_memmap": False,
                        }  # Transfer selected matrix ownership.
                        _runtime.cleanup_feature_source_arrays(
                            feature_source_arrays, config=config
                        )  # The ordered subsets own their buffers. Release the full mappings before spilling.
                        _runtime.maybe_spill_feature_source_arrays(
                            extra_trees_evaluation_arrays, file, config=config
                        )  # Spill selected matrices through existing lifecycle.
                        X_train_extra_trees = extra_trees_evaluation_arrays[
                            "X_train_scaled"
                        ]  # Use retained Extra Trees training matrix.
                        X_test_extra_trees = extra_trees_evaluation_arrays[
                            "X_test_scaled"
                        ]  # Use retained Extra Trees test matrix.
                    # Yield Extra Trees feature matrices.
                    yield (
                        "Extra Trees Features",
                        X_train_extra_trees,
                        X_test_extra_trees,
                        extra_trees_actual_features,
                        None,
                    )
                finally:
                    _runtime.cleanup_feature_source_arrays(
                        extra_trees_evaluation_arrays, config=config
                    )  # Close and delete selected Extra Trees spill mappings.
                    extra_trees_evaluation_arrays = None  # Prevent repeated Extra Trees cleanup.
                    del (
                        X_train_extra_trees,
                        X_test_extra_trees,
                    )  # Release Extra Trees subset arrays after caller finishes or aborts this mode.
                    _runtime.gc.collect()  # Reclaim Extra Trees subset memory before the next feature mode.
            else:  # Report duplicate Extra Trees mode suppression.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Extra Trees Features skipped because it is equivalent"
                    f" to an existing feature-set mode.{_runtime.Style.RESET_ALL}"
                )  # Log duplicate Extra Trees mode.
                del X_train_extra_trees, X_test_extra_trees  # Release duplicate Extra Trees subset arrays immediately.
                _runtime.gc.collect()  # Reclaim duplicate Extra Trees subset memory.

    if use_ga and target_feature_mode in (None, "GA Features"):  # Resolve GA features only when required.
        X_train_ga, ga_actual_features = _runtime.get_feature_subset(
            feature_source_arrays["X_train_scaled"], ga_selected_features, feature_names
        )  # Materialize GA training subset for this mode.
        X_test_ga, _ = _runtime.get_feature_subset(
            feature_source_arrays["X_test_scaled"], ga_selected_features, feature_names
        )  # Materialize GA test subset for this mode.
        if X_train_ga is not None and X_train_ga.shape[1] > 0:  # Yield GA only when at least one feature exists.
            ga_signature = (
                "features",
                tuple(sorted(_runtime.sanitize_feature_name(feature) for feature in ga_actual_features)),
            )  # Build GA feature identity.
            if ga_signature not in feature_signatures:  # Suppress duplicate GA mode.
                feature_signatures.add(ga_signature)  # Register GA feature identity.
                try:
                    if target_feature_mode == "GA Features":  # Release full source before sole GA evaluation.
                        ga_evaluation_arrays = {
                            "X_train_scaled": X_train_ga,
                            "X_test_scaled": X_test_ga,
                            "spilled_to_memmap": False,
                        }  # Transfer selected matrix ownership.
                        _runtime.cleanup_feature_source_arrays(
                            feature_source_arrays, config=config
                        )  # The ordered subsets own their buffers. Release the full mappings before spilling.
                        _runtime.maybe_spill_feature_source_arrays(
                            ga_evaluation_arrays, file, config=config
                        )  # Spill selected matrices through existing lifecycle.
                        X_train_ga = ga_evaluation_arrays["X_train_scaled"]  # Use retained GA training matrix.
                        X_test_ga = ga_evaluation_arrays["X_test_scaled"]  # Use retained GA test matrix.
                    yield "GA Features", X_train_ga, X_test_ga, ga_actual_features, None  # Yield GA feature matrices.
                finally:
                    _runtime.cleanup_feature_source_arrays(
                        ga_evaluation_arrays, config=config
                    )  # Close and delete selected GA spill mappings.
                    ga_evaluation_arrays = None  # Prevent repeated GA cleanup.
                    del X_train_ga, X_test_ga  # Release GA subset arrays after caller finishes or aborts this mode.
                    _runtime.gc.collect()  # Reclaim GA subset memory before the next feature mode.
            else:  # Report duplicate GA mode suppression.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] GA Features skipped because it is equivalent to an"
                    f" existing feature-set mode.{_runtime.Style.RESET_ALL}"
                )  # Log duplicate GA mode.
                del X_train_ga, X_test_ga  # Release duplicate GA subset arrays immediately.
                _runtime.gc.collect()  # Reclaim duplicate GA subset memory.

    if (
        use_pca and use_rfe and target_feature_mode is None
    ):  # Materialize RFE before PCA releases shared source matrices.
        source_total_nbytes = _runtime.get_array_nbytes(
            feature_source_arrays["X_train_scaled"]
        ) + _runtime.get_array_nbytes(
            feature_source_arrays["X_test_scaled"]
        )  # Calculate the shared source footprint before selecting RFE columns.
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}[MEMORY] Preparing RFE matrices from source train"
            f" shape={feature_source_arrays['X_train_scaled'].shape},"
            f" dtype={feature_source_arrays['X_train_scaled'].dtype}; test"
            f" shape={feature_source_arrays['X_test_scaled'].shape},"
            f" dtype={feature_source_arrays['X_test_scaled'].dtype}; expected"
            f" size={source_total_nbytes / (1024 ** 3):.2f} GiB.{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log the exact staged RFE source layout once.
        X_train_rfe, rfe_actual_features = _runtime.get_feature_subset(
            feature_source_arrays["X_train_scaled"], rfe_selected_features, feature_names
        )  # Stage the exact RFE training columns before releasing the source matrix.
        X_test_rfe, _ = _runtime.get_feature_subset(
            feature_source_arrays["X_test_scaled"], rfe_selected_features, feature_names
        )  # Stage the exact RFE testing columns before releasing the source matrix.
        rfe_materialized = True  # Mark RFE as independent from the full source matrices.

    if use_pca and target_feature_mode in (None, "PCA Components"):  # Resolve PCA features only when required.
        try:  # Preserve existing PCA failure tolerance.
            X_train_pca, X_test_pca, pca_transformer = _runtime.apply_pca_transformation(
                feature_source_arrays["X_train_scaled"],
                feature_source_arrays["X_test_scaled"],
                pca_n_components,
                file,
                config=config,
                feature_names=pca_input_feature_names if pca_input_feature_names is not None else feature_names,
                scaler=scaler,
                source_files=source_files,
                cache_context=pca_cache_context,
                fit_row_count=pca_fit_row_count,
                # Materialize PCA matrices fitted on original training rows with strict source, scaling, and split
                # provenance.
            )
        except Exception as e:  # Skip PCA mode when transformation fails.
            _exit_if_coordinator_memory_exhaustion()
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] PCA Components skipped because transformation failed for"
                f" {_runtime.BackgroundColors.CYAN}{file}{_runtime.BackgroundColors.YELLOW}:"
                f" {e}{_runtime.Style.RESET_ALL}"
            )  # Log PCA transformation failure.
            X_train_pca, X_test_pca, pca_transformer = None, None, None  # Suppress PCA mode after failure.
        keep_source = feature_sets_config.get("_stacking_folds", False) and X_train_pca is not None
        if not keep_source:
            _runtime.cleanup_feature_source_arrays(feature_source_arrays, config=config)
        if (
            X_train_pca is not None and X_test_pca is not None
        ):  # Reuse the existing spill lifecycle for large dense PCA outputs.
            pca_evaluation_arrays = {
                "X_train_scaled": X_train_pca,
                "X_test_scaled": X_test_pca,
                "spilled_to_memmap": False,
            }  # Transfer PCA matrix ownership into an independently cleaned holder.
            _runtime.maybe_spill_feature_source_arrays(
                pca_evaluation_arrays, file, config=config
            )  # Replace oversized PCA outputs with exact disk-backed matrices when configured.
            X_train_pca = pca_evaluation_arrays[
                "X_train_scaled"
            ]  # Evaluate classifiers on the retained PCA training matrix.
            X_test_pca = pca_evaluation_arrays[
                "X_test_scaled"
            ]  # Evaluate classifiers on the retained PCA testing matrix.
        if X_train_pca is not None and X_test_pca is not None:  # Yield PCA only when both matrices exist.
            pca_signature = ("pca", int(X_train_pca.shape[1]))  # Build PCA component identity.
            if pca_signature not in feature_signatures:  # Suppress duplicate PCA mode.
                feature_signatures.add(pca_signature)  # Register PCA component identity.
                try:
                    print(
                        f"{_runtime.BackgroundColors.GREEN}[INFO] Starting model evaluation on PCA Components with"
                        f" {_runtime.BackgroundColors.CYAN}{X_train_pca.shape[1]}{_runtime.BackgroundColors.GREEN}"
                        f" features.{_runtime.Style.RESET_ALL}"
                    )  # Mark the boundary between PCA transformation and classifier evaluation.
                    # Yield PCA matrices with synthetic names and fitted preprocessing.
                    if keep_source:
                        from utils.stacking.fold_preprocessing import projection_scope

                        with projection_scope(
                            feature_source_arrays["X_train_scaled"], pca_transformer, pca_fit_row_count
                        ):
                            yield "PCA Components", X_train_pca, X_test_pca, None, pca_transformer
                    else:
                        yield "PCA Components", X_train_pca, X_test_pca, None, pca_transformer
                finally:
                    if keep_source:
                        _runtime.cleanup_feature_source_arrays(feature_source_arrays, config=config)
                    _runtime.cleanup_feature_source_arrays(
                        pca_evaluation_arrays, config=config
                    )  # Close and remove PCA memmaps after this feature mode finishes.
                    pca_evaluation_arrays = None  # Prevent repeated cleanup after PCA evaluation.
                    del X_train_pca, X_test_pca  # Release PCA matrices after caller finishes or aborts this mode.
                    _runtime.gc.collect()  # Reclaim PCA memory before the next feature mode.
            else:
                _runtime.cleanup_feature_source_arrays(
                    pca_evaluation_arrays, config=config
                )  # Close and remove duplicate PCA memmaps immediately.
                pca_evaluation_arrays = None  # Prevent repeated cleanup after duplicate suppression.
                del X_train_pca, X_test_pca  # Release duplicate PCA matrices immediately.
                _runtime.gc.collect()  # Reclaim duplicate PCA memory.

    if use_rfe and target_feature_mode in (None, "RFE Features"):  # Resolve RFE features only when required.
        try:  # Keep owned RFE matrices valid until every classifier and explainability consumer finishes.
            if not rfe_materialized:  # Materialize RFE normally when PCA did not require early source release.
                source_total_nbytes = _runtime.get_array_nbytes(
                    feature_source_arrays["X_train_scaled"]
                ) + _runtime.get_array_nbytes(
                    feature_source_arrays["X_test_scaled"]
                )  # Calculate the source footprint before selecting RFE columns.
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.GREEN}[MEMORY] Preparing RFE matrices from source train"
                    f" shape={feature_source_arrays['X_train_scaled'].shape},"
                    f" dtype={feature_source_arrays['X_train_scaled'].dtype}; test"
                    f" shape={feature_source_arrays['X_test_scaled'].shape},"
                    f" dtype={feature_source_arrays['X_test_scaled'].dtype}; expected"
                    f" size={source_total_nbytes / (1024 ** 3):.2f} GiB.{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Log the exact RFE source layout once.
                X_train_rfe, rfe_actual_features = _runtime.get_feature_subset(
                    feature_source_arrays["X_train_scaled"], rfe_selected_features, feature_names
                )  # Materialize RFE training columns once in their selected order.
                X_test_rfe, _ = _runtime.get_feature_subset(
                    feature_source_arrays["X_test_scaled"], rfe_selected_features, feature_names
                )  # Materialize RFE testing columns once in their selected order.
                rfe_materialized = True  # Mark RFE as independent from the full source matrices.
            if X_train_rfe is not None and X_train_rfe.shape[1] > 0:  # Yield RFE only when at least one feature exists.
                rfe_signature = (
                    "features",
                    tuple(sorted(_runtime.sanitize_feature_name(feature) for feature in rfe_actual_features)),
                )  # Build RFE feature identity.
                if rfe_signature not in feature_signatures:  # Suppress duplicate RFE mode.
                    feature_signatures.add(rfe_signature)  # Register RFE feature identity.
                    _runtime.cleanup_feature_source_arrays(
                        feature_source_arrays, config=config
                    )  # Release the final full source references before RFE classifiers run.
                    _runtime.verbose_output(
                        f"{_runtime.BackgroundColors.GREEN}[MEMORY] Released previous feature-set source matrices"
                        f" before RFE evaluation.{_runtime.Style.RESET_ALL}",
                        config=config,
                    )  # Confirm the source lifecycle boundary.
                    rfe_total_nbytes = _runtime.get_array_nbytes(X_train_rfe) + _runtime.get_array_nbytes(
                        X_test_rfe
                    )  # Calculate the complete RFE matrix footprint.
                    rfe_evaluation_arrays = {
                        "X_train_scaled": X_train_rfe,
                        "X_test_scaled": X_test_rfe,
                        "spilled_to_memmap": False,
                    }  # Transfer RFE matrix ownership into an independently cleaned holder.
                    _runtime.maybe_spill_feature_source_arrays(
                        rfe_evaluation_arrays, file, config=config
                    )  # Spill oversized RFE outputs through the existing exact-value memmap lifecycle.
                    X_train_rfe = rfe_evaluation_arrays[
                        "X_train_scaled"
                    ]  # Evaluate classifiers on the retained RFE training matrix.
                    X_test_rfe = rfe_evaluation_arrays[
                        "X_test_scaled"
                    ]  # Evaluate classifiers on the retained RFE testing matrix.
                    rfe_storage = (
                        "memmap" if rfe_evaluation_arrays.get("spilled_to_memmap", False) else "RAM"
                    )  # Resolve the active RFE storage type for diagnostics.
                    _runtime.verbose_output(
                        f"{_runtime.BackgroundColors.GREEN}[MEMORY] RFE matrices ready: train"
                        f" shape={X_train_rfe.shape}, dtype={X_train_rfe.dtype}; test shape={X_test_rfe.shape},"
                        f" dtype={X_test_rfe.dtype}; expected size={rfe_total_nbytes / (1024 ** 3):.2f} GiB;"
                        f" storage={rfe_storage}; spill"
                        f" directory={rfe_evaluation_arrays.get('spill_temp_dir')}.{_runtime.Style.RESET_ALL}",
                        config=config,
                    )  # Log the exact RFE output layout and ownership once.
                    # Yield RFE matrices for the complete classifier lifecycle.
                    yield "RFE Features", X_train_rfe, X_test_rfe, rfe_actual_features, None
                else:  # Report duplicate RFE mode suppression.
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}[WARNING] RFE Features skipped because it is equivalent to"
                        f" an existing feature-set mode.{_runtime.Style.RESET_ALL}"
                    )  # Log duplicate RFE mode.
        finally:  # Release RFE resources on completion, cache recovery, exceptions, or interruption.
            rfe_spill_temp_dir = (
                rfe_evaluation_arrays.get("spill_temp_dir") if rfe_evaluation_arrays is not None else None
            )  # Preserve the owned path for cleanup confirmation.
            _runtime.cleanup_feature_source_arrays(
                rfe_evaluation_arrays, config=config
            )  # Close mappings, remove spill files, and clear RFE ownership.
            rfe_evaluation_arrays = None  # Prevent repeated cleanup after the RFE lifecycle ends.
            if rfe_spill_temp_dir is not None:  # Report removal only when this RFE mode created spill files.
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.GREEN}[MEMORY] Removed RFE spill directory:"
                    f" {_runtime.BackgroundColors.CYAN}{rfe_spill_temp_dir}{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Confirm RFE spill cleanup.
            _runtime.gc.collect()  # Reclaim released RFE arrays before generator completion.


class FeatureEvaluationRuntime(Protocol):
    """Collaborators supplied by the public Stacking entry point."""

    BackgroundColors: Any
    Style: Any
    build_array_memory_metadata: Callable[..., Any]
    evaluate_single_feature_set: Callable[..., Any]
    gc: Any
    memory_watcher_enabled: Callable[..., Any]
    os: Any
    write_memory_phase_event: Callable[..., Any]


def _run_feature_evaluations(
    feature_sets_iter,
    feature_mode_name,
    artifact_recovery_target,
    individual_models,
    stacking_model,
    stacking_enabled,
    y_train,
    y_test,
    file,
    execution_mode_str,
    attack_types_combined,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    hyperparams_map,
    scaler,
    label_encoder,
    pca_input_feature_names,
    target_column_name,
    pca_source_files,
    total_steps,
    current_combination,
    progress_bar,
    config,
    cache_dict,
    effective_cache_ref,
    hyperparameters_enabled,
    train_row_metadata,
    test_row_metadata,
    preprocessing_time_s,
    pending_run_duration_tasks,
    all_results,
    *,
    _runtime: FeatureEvaluationRuntime,
) -> int:
    """Evaluate and release one lazy feature subset at a time."""
    for idx, (name, X_train_subset, X_test_subset, subset_feature_names_list, transformer) in enumerate(
        feature_sets_iter, start=1
    ):  # Evaluate one materialized feature set at a time
        if (
            feature_mode_name is not None and name != feature_mode_name
        ):  # Skip feature matrices outside current canonical sequential group.
            del X_train_subset, X_test_subset  # Release skipped yielded matrices before source spilling.
            del subset_feature_names_list, transformer  # Release skipped yielded metadata before source spilling.
            _runtime.gc.collect()  # Reclaim skipped full matrices before next feature-set materialization.
            continue  # Advance without evaluating an out-of-group feature set.
        if artifact_recovery_target is not None and name != artifact_recovery_target[0]:
            del X_train_subset, X_test_subset  # Release skipped yielded matrices before source spilling.
            del subset_feature_names_list, transformer  # Release skipped yielded metadata before source spilling.
            _runtime.gc.collect()  # Reclaim skipped full matrices before next feature-set materialization.
            continue  # Materialize only as needed until the missing feature-set artifact is reached.
        if X_train_subset.shape[1] == 0:  # Verify if the subset is empty
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Skipping {name}. No features"
                f" selected.{_runtime.Style.RESET_ALL}"
            )  # Output warning
            for event_name in ("before_feature_set_evaluation", "after_feature_set_evaluation"):
                _runtime.write_memory_phase_event(
                    event_name,
                    config=config,
                    dataset_identity=_runtime.os.path.basename(str(file)),
                    dataset_source=file,
                    execution_mode=execution_mode_str,
                    attack_scope=attack_types_combined,
                    data_source=data_source_label,
                    experiment_mode=experiment_mode,
                    augmentation_ratio=augmentation_ratio,
                    feature_set_name=name,
                    hyperparameter_mode=(
                        "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
                    ),
                    train_sample_count=len(y_train),
                    test_sample_count=len(y_test),
                    feature_count=0,
                    event_outcome="skipped_empty",
                )
            progress_bar.update(
                len(individual_models) + (1 if stacking_enabled else 0)
            )  # Skip exactly the steps represented by this empty feature set
            current_combination += len(individual_models) + (
                1 if stacking_enabled else 0
            )  # Keep shared combination numbering aligned with skipped steps
            continue  # Skip to the next set

        feature_phase_metadata = {
            "dataset_identity": _runtime.os.path.basename(str(file)),
            "dataset_source": file,
            "execution_mode": execution_mode_str,
            "attack_scope": attack_types_combined,
            "data_source": data_source_label,
            "experiment_mode": experiment_mode,
            "augmentation_ratio": augmentation_ratio,
            "feature_set_name": name,
            "hyperparameter_mode": (
                "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
            ),
            "train_sample_count": len(y_train),
            "test_sample_count": len(y_test),
            "feature_count": X_train_subset.shape[1],
        }  # Build reusable feature-set metadata
        if _runtime.memory_watcher_enabled(config):  # Add exact matrix layout only when watcher diagnostics are active
            feature_phase_metadata.update(
                _runtime.build_array_memory_metadata("X_train_subset", X_train_subset)
            )  # Add train subset memory metadata
            feature_phase_metadata.update(
                _runtime.build_array_memory_metadata("X_test_subset", X_test_subset)
            )  # Add test subset memory metadata
        _runtime.write_memory_phase_event(
            "before_feature_set_evaluation", config=config, **feature_phase_metadata, event_outcome="starting"
        )  # Publish feature-set evaluation start
        individual_results, stacking_result_entry, current_combination = _runtime.evaluate_single_feature_set(
            idx,
            name,
            X_train_subset,
            X_test_subset,
            subset_feature_names_list,
            individual_models,
            stacking_model,
            y_train,
            y_test,
            file,
            execution_mode_str,
            attack_types_combined,
            data_source_label,
            experiment_id,
            experiment_mode,
            augmentation_ratio,
            hyperparams_map,
            scaler,
            label_encoder,
            transformer,
            pca_input_feature_names,
            target_column_name,
            pca_source_files,
            total_steps,
            current_combination,
            progress_bar,
            stacking_enabled=stacking_enabled,
            config=config,
            cache_dict=cache_dict,
            cache_ref_file=effective_cache_ref,
            hyperparameters_enabled=hyperparameters_enabled,
            train_row_metadata=train_row_metadata,
            test_row_metadata=test_row_metadata,
            preprocessing_time_s=preprocessing_time_s,
            pending_run_duration_tasks=pending_run_duration_tasks,
            # Evaluate all individual classifiers and stacking model on this non-empty feature subset with resume
            # support
        )
        _runtime.write_memory_phase_event(
            "after_feature_set_evaluation", config=config, **feature_phase_metadata, event_outcome="completed"
        )  # Publish feature-set evaluation completion

        all_results.update(individual_results)  # Merge this feature set's results into the global results dict
        if stacking_result_entry is not None:  # Store stacking result only when stacking evaluation was enabled
            all_results[(name, "StackingClassifier")] = stacking_result_entry  # Store stacking result with key
        del (
            X_train_subset,
            X_test_subset,
            subset_feature_names_list,
            transformer,
            individual_results,
            stacking_result_entry,
        )  # Release feature-set arrays, transformer reference, and transient results after this mode
        _runtime.gc.collect()  # Reclaim feature-set memory before constructing the next mode
    return current_combination


def evaluate_on_dataset(
    file,
    _owned_df,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    base_models,
    data_source_label='Original',
    hyperparams_map=None,
    experiment_id=None,
    experiment_mode='original_only',
    augmentation_ratio=None,
    execution_mode_str='separate_files',
    attack_types_combined=None,
    _owned_df_augmented_for_training=None,
    _owned_df_augmented_for_testing=None,
    config=None,
    cache_ref_file=None,
    hyperparameters_enabled=None,
    grid_progress=None,
    source_files=None,
    artifact_recovery_target=None,
    feature_mode_name=None,
    extra_trees_selected_features=None,
    planned_classifier_names=None,
    prepared_original_splits=None,
    *,
    _runtime,
):
    """
    Train on fixed original data, optionally augmented only after the original split.
    :param file: Path to the dataset file
    :param df: DataFrame with the original dataset (used for test set)
    :param feature_names: List of feature column names
    :param ga_selected_features: GA selected features
    :param pca_n_components: Number of PCA components
    :param rfe_selected_features: RFE selected features
    :param extra_trees_selected_features: Extra Trees selected features
    :param base_models: Dictionary of base models to evaluate
    :param data_source_label: Label for the original or augmented training source
    :param hyperparams_map: Dictionary mapping model names to hyperparameter dicts
    :param experiment_id: Unique experiment identifier for traceability
    :param experiment_mode: Experiment mode string ('original_only' or 'original_training_augmented_training')
    :param augmentation_ratio: Augmentation ratio float (e.g., 0.50) or None for original-only
    :param execution_mode_str: Execution mode string ('separate_files' or 'combined_files')
    :param attack_types_combined: List of attack types for combined files evaluation or None for separate files
        evaluation
    :param df_augmented_for_training: Optional synthetic DataFrame used only after original split creation
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param cache_ref_file: Override file path to use when computing the cache file location (required when file is
        'combined_files_combined')
    :param hyperparameters_enabled: Explicit hyperparameter mode flag for progress labels and result flow
    :param source_files: Ordered original source files used to construct the training dataset.
    :param artifact_recovery_target: Optional feature-set and classifier identity for original-only artifact recovery.
    :param feature_mode_name: Optional single feature mode selected by canonical sequential scheduling.
    :param planned_classifier_names: Optional ordered classifier identities selected by skip-filtered planning.
    :return: Dictionary mapping (feature_set, model_name) to results
    """

    df = _owned_df.pop()
    df_augmented_for_testing = _owned_df_augmented_for_testing.pop()
    df_augmented_for_training = _owned_df_augmented_for_training.pop()

    feature_source = FeatureSourceOwner()
    feature_sets_iter = None  # Initialized before try so generator cleanup is always safe
    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        if artifact_recovery_target is not None:
            config = _runtime.copy.deepcopy(config)  # Do not mutate the caller's retention policy.
            config.setdefault("stacking", {})[
                "keep_trained_models"
            ] = True  # Legacy inference needs the reconstructed artifact.

        if hyperparameters_enabled is None:  # If caller did not provide an explicit HP mode flag
            hyperparameters_enabled = bool(hyperparams_map)  # Preserve legacy inference for older callers
        if (
            experiment_mode == "original_training_augmented_testing"
        ):  # Migrate legacy orchestration onto train-time augmentation.
            experiment_mode = (  # Prevent old augmented-testing cache identities from matching.
                "original_training_augmented_training"
            )
            data_source_label = str(data_source_label).replace(
                "Augmented@", "TrainingAugmented@"
            )  # Correct persisted source wording.
        if (
            df_augmented_for_training is None and df_augmented_for_testing is not None
        ):  # Accept existing caller data during migration.
            df_augmented_for_training = (
                df_augmented_for_testing  # Route legacy synthetic input to fixed-split training augmentation.
            )

        plan = prepare_feature_plan(
            feature_names,
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
            base_models,
            planned_classifier_names,
            artifact_recovery_target,
            feature_mode_name,
            hyperparameters_enabled,
            hyperparams_map,
            augmentation_ratio,
            grid_progress,
            config,
            _runtime=_runtime,
        )
        ga_selected_features = plan.ga_selected_features
        rfe_selected_features = plan.rfe_selected_features
        extra_trees_selected_features = plan.extra_trees_selected_features
        evaluation_plan = plan.evaluation_plan
        stacking_enabled = plan.stacking_enabled

        provenance = describe_dataset_provenance(
            file,
            df,
            prepared_original_splits,
            source_files,
            execution_mode_str,
            experiment_mode,
            data_source_label,
            augmentation_ratio,
            attack_types_combined,
            artifact_recovery_target,
            config,
            _runtime=_runtime,
        )
        pca_input_feature_names = provenance.numeric_columns
        pca_source_files = provenance.source_files
        pca_cache_context = provenance.pca_context
        target_column_name = provenance.target_column

        effective_cache_ref, cache_dict, pending_run_duration_tasks = forecast_pending_evaluation(
            file,
            cache_ref_file,
            artifact_recovery_target,
            feature_names,
            pca_n_components,
            plan,
            provenance.sample_count,
            data_source_label,
            execution_mode_str,
            attack_types_combined,
            grid_progress,
            config,
            _runtime=_runtime,
        )

        stacking_model = (
            _runtime.build_evaluation_stacking_model(base_models, config=config) if stacking_enabled else None
        )  # Build only an unfitted stacking prototype.
        individual_models = {
            key: value
            for key, value in plan.planned_models.items()
            if artifact_recovery_target is None
            or (artifact_recovery_target[1] != "StackingClassifier" and key == artifact_recovery_target[1])
        }  # Restrict recovery and skip-filtered execution without retaining fitted estimators.
        if grid_progress is None:
            total_steps = len(evaluation_plan)
            progress_bar = _runtime.tqdm(
                total=total_steps,
                desc=f"{data_source_label} Data",
                file=_runtime.sys.stdout,
                disable=not _runtime.interactive_terminal_attached(_runtime.sys.stdout),
            )  # Render local evaluation progress interactively only on an attached terminal.
            all_results: dict[Any, Any] = {}
            current_combination = 1
        else:
            total_steps = grid_progress["total_steps"]
            progress_bar = grid_progress["progress_bar"]
            all_results = {}
            current_combination = grid_progress["current_combination"]

        if experiment_mode == "legacy_original_training_augmented_testing":
            owned_legacy_training = [df_augmented_for_training]
            del df_augmented_for_training
            return evaluate_legacy_augmented_data(
                file,
                df,
                owned_legacy_training,
                feature_names,
                pca_n_components,
                plan,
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
                config,
                cache_ref_file,
                effective_cache_ref,
                hyperparameters_enabled,
                provenance,
                cache_dict,
                grid_progress,
                progress_bar,
                total_steps,
                current_combination,
                all_results,
                pending_run_duration_tasks=pending_run_duration_tasks,
                _runtime=_runtime,
            )

        original_input = [df]
        del df
        training = prepare_dataset_training_data(
            file,
            original_input,
            prepared_original_splits,
            df_augmented_for_training,
            individual_models,
            stacking_enabled,
            experiment_mode,
            augmentation_ratio,
            execution_mode_str,
            pca_input_feature_names,
            pca_cache_context,
            config,
            feature_source,
            _runtime=_runtime,
        )
        if training is None:
            return {}
        feature_source_arrays = feature_source.arrays
        y_train, y_test = training.y_train, training.y_test
        scaler, label_encoder = training.scaler, training.label_encoder
        train_row_metadata, test_row_metadata = training.train_row_metadata, training.test_row_metadata
        pca_fit_row_count, preprocessing_time_s = training.pca_fit_row_count, training.preprocessing_time_s
        del training
        del df_augmented_for_training, df_augmented_for_testing  # Drop evaluator references to raw synthetic data.
        _runtime.gc.collect()  # Reclaim released dataframe memory before feature-set materialization.

        if experiment_mode == "original_training_augmented_training":
            _runtime.maybe_spill_feature_source_arrays(
                feature_source_arrays, file, config=config
            )  # Spill before the first/full classifier, not after it.
        target_feature_mode = (
            feature_mode_name
            if feature_mode_name is not None
            else (artifact_recovery_target[0] if artifact_recovery_target is not None else None)
        )  # Resolve the sole feature mode required by this invocation.
        feature_sets_iter = _runtime.iterate_feature_sets_sequentially(
            feature_source_arrays,
            feature_names,
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
            file,
            {**plan.feature_sets_config, "_stacking_folds": stacking_enabled},
            config,
            scaler=scaler,
            source_files=pca_source_files,
            pca_cache_context=pca_cache_context,
            pca_input_feature_names=pca_input_feature_names,
            target_feature_mode=target_feature_mode,
            pca_fit_row_count=pca_fit_row_count,
            # Create the lazy feature-set iterator with exact PCA source, feature, scaler, split, and fit-population
            # provenance.
        )
        current_combination = _run_feature_evaluations(
            feature_sets_iter,
            feature_mode_name,
            artifact_recovery_target,
            individual_models,
            stacking_model,
            stacking_enabled,
            y_train,
            y_test,
            file,
            execution_mode_str,
            attack_types_combined,
            data_source_label,
            experiment_id,
            experiment_mode,
            augmentation_ratio,
            hyperparams_map,
            scaler,
            label_encoder,
            pca_input_feature_names,
            target_column_name,
            pca_source_files,
            total_steps,
            current_combination,
            progress_bar,
            config,
            cache_dict,
            effective_cache_ref,
            hyperparameters_enabled,
            train_row_metadata,
            test_row_metadata,
            preprocessing_time_s,
            pending_run_duration_tasks,
            all_results,
            _runtime=_runtime,
        )

        if grid_progress is None:  # Close only progress bars created by this standalone evaluation
            progress_bar.close()  # Close local progress bar
        else:  # Persist the next counter for the following HP/augmentation grid slice
            grid_progress["current_combination"] = (
                current_combination  # Advance the shared full-grid combination counter
            )
        if feature_sets_iter is not None and hasattr(
            feature_sets_iter, "close"
        ):  # Close the generator before deleting source memmaps
            feature_sets_iter.close()  # Trigger generator-side subset cleanup if not already exhausted
        _runtime.cleanup_feature_source_arrays(
            feature_source_arrays, config=config
        )  # Release full source arrays or temporary memmaps before returning result metadata
        feature_source.arrays = None  # Prevent duplicate cleanup in the outer finally
        del (
            y_train,
            y_test,
            scaler,
            label_encoder,
            train_row_metadata,
            test_row_metadata,
        )  # Release labels, fitted preprocessing, and row provenance before returning result metadata
        _runtime.gc.collect()  # Reclaim split/scaled arrays after all feature modes complete
        return all_results  # Return dictionary of results
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
    finally:
        try:  # Always close the active feature iterator before source cleanup
            if feature_sets_iter is not None and hasattr(feature_sets_iter, "close"):  # Verify iterator supports close
                feature_sets_iter.close()  # Trigger generator-side cleanup on failures and interrupts
        except Exception:
            pass  # Do not mask the primary exception
        try:  # Always release feature source arrays and spill files
            _runtime.cleanup_feature_source_arrays(
                feature_source.arrays, config=config
            )  # Cleanup is a no-op when already completed
        except Exception:
            pass  # Do not mask the primary exception


def process_augmented_data_evaluation(
    file,
    df_original_cleaned,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    base_models,
    hp_params_map,
    results_original,
    config=None,
    *,
    _runtime,
):
    """
    Handles complete augmented data evaluation workflow with ratio-based experiments.
    For each ratio in config.get("stacking", {}).get("augmentation_ratios", [0.25, 0.50, 0.75, 1.00]), samples augmented
    data proportionally,
    merges with original, evaluates classifiers, and compares against original baseline.

    :param file: Original file path
    :param df_original_cleaned: Cleaned original dataframe
    :param feature_names: List of feature names
    :param ga_selected_features: Features selected by genetic algorithm
    :param pca_n_components: Number of PCA components
    :param rfe_selected_features: Features selected by RFE
    :param extra_trees_selected_features: Features selected by Extra Trees
    :param base_models: Dictionary of base models
    :param hp_params_map: Hyperparameters mapping
    :param results_original: Results from original data evaluation
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Processing augmented data evaluation for:"
            f" {_runtime.BackgroundColors.CYAN}{file}{_runtime.Style.RESET_ALL}"
        )  # Output the verbose message

        df_augmented_cleaned = _runtime.load_and_validate_augmented_data(
            file, df_original_cleaned, config=config
        )  # Load, preprocess, and validate augmented data

        if df_augmented_cleaned is None:  # If augmented data could not be loaded or validated
            return  # Exit function early when no valid augmented data is available

        augmentation_ratios = config.get("stacking", {}).get(
            "augmentation_ratios", [0.25, 0.50, 0.75, 1.00]
        )  # Retrieve the list of ratios to evaluate

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}{'='*100}{_runtime.Style.RESET_ALL}"
        )  # Print separator line for visual clarity
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}RATIO-BASED DATA AUGMENTATION"
            f" EXPERIMENTS{_runtime.Style.RESET_ALL}"
        )  # Print header for the ratio-based experiments section
        print(
            f"{_runtime.BackgroundColors.GREEN}Ratios to evaluate:"
            f" {_runtime.BackgroundColors.CYAN}{[f'{int(r*100)}%' for r in augmentation_ratios]}{
                _runtime.Style.RESET_ALL
            }"
        )  # Print the list of ratios that will be evaluated
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}{'='*100}{_runtime.Style.RESET_ALL}\n"
        )  # Print closing separator line
        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT,
            [
                "[SEPARATE_FILES] Starting ratio-based augmentation experiments | file:"
                f" {_runtime.os.path.basename(file)} | ratios: {[f'{int(r * 100)}%' for r in augmentation_ratios]}"
            ],
        )  # Notify Telegram about augmentation ratio experiments start

        all_ratio_results = {}  # Dictionary to store results for each ratio: {ratio: results_dict}

        for ratio_idx, ratio in enumerate(augmentation_ratios, start=1):  # Iterate over each augmentation ratio
            results_ratio = _runtime.run_single_ratio_experiment(
                file,
                df_original_cleaned,
                df_augmented_cleaned,
                feature_names,
                ga_selected_features,
                pca_n_components,
                rfe_selected_features,
                extra_trees_selected_features,
                base_models,
                hp_params_map,
                ratio,
                ratio_idx,
                len(augmentation_ratios),
                config,
            )  # Execute the experiment for this specific ratio

            if results_ratio is not None:  # If the ratio experiment produced valid results
                all_ratio_results[ratio] = results_ratio  # Store the results for this ratio in the results dictionary

        del df_augmented_cleaned  # Release augmented data to free memory after all ratio experiments
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from augmented data

        if not all_ratio_results:  # If no ratio experiments produced valid results
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: No ratio experiments completed successfully. Skipping"
                f" comparison report.{_runtime.Style.RESET_ALL}"
            )  # Print warning about no completed experiments
            return  # Exit function early when no results are available

        comparison_results = _runtime.generate_ratio_comparison_report(
            results_original, all_ratio_results, config=config
        )  # Generate the comparison report across all ratios

        _runtime.save_augmentation_comparison_results(file, comparison_results)  # Save comparison results to CSV file

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Data augmentation ratio-based"
            f" comparison complete!{_runtime.Style.RESET_ALL}"
        )  # Print success message indicating all ratio experiments are done
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def process_single_file_evaluation(
    file,
    combined_df,
    combined_file_for_features,
    config=None,
    *,
    _runtime,
):
    """
    Processes evaluation for a single file including feature loading, model preparation, and evaluation.

    :param file: File path to process
    :param combined_df: Combined dataframe (used if file == "combined")
    :param combined_file_for_features: File to use for feature selection metadata
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Starting single file evaluation for:"
            f" {_runtime.BackgroundColors.CYAN}{file}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        _runtime.print_file_processing_header(file, config=config)  # Print formatted header

        if config.get("stacking", {}).get(
            "automl_only", False
        ):  # Bypass regular single-file evaluation in isolated AutoML mode.
            df_original_cleaned, feature_names = _runtime.load_and_preprocess_dataset(
                file, combined_df, config=config
            )  # Prepare the sole AutoML dataset input.
            if df_original_cleaned is not None:  # Run only when preprocessing produced a usable dataset.
                _runtime.run_automl_pipeline(
                    file, df_original_cleaned, feature_names, config=config
                )  # Execute the sole requested pipeline.
            return  # Prevent feature artifacts, classifier planning, and regular result exports.

        file_for_features = (
            combined_file_for_features if file == "combined" else file
        )  # Determine which file to use for feature selection metadata
        inputs = combined_df.attrs.get("combined_inputs") if file == "combined" and combined_df is not None else None
        with ranking_scope("combined_files" if file == "combined" else "separate_files", inputs) as imports:
            ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features = (
                _runtime.load_feature_selection_results(file_for_features, config=config)
            )  # Load feature selection results

        df_original_cleaned, feature_names = _runtime.load_and_preprocess_dataset(
            file, combined_df, config=config
        )  # Load and preprocess the dataset

        imports.validate(df_original_cleaned, config)
        if df_original_cleaned is None:  # If loading or preprocessing failed
            return  # Exit function early

        base_models, hp_params_map = _runtime.prepare_models_with_hyperparameters(
            file, config=config
        )  # Prepare base models with hyperparameters

        original_experiment_id = _runtime.generate_experiment_id(
            file, "original_only"
        )  # Generate unique experiment ID for the original-only evaluation

        test_data_augmentation = config.get("execution", {}).get(
            "test_data_augmentation", False
        )  # Get test data augmentation flag from config
        augmentation_ratios = config.get("stacking", {}).get(
            "augmentation_ratios", [0.25, 0.50, 0.75, 1.00]
        )  # Get augmentation ratios from config

        if test_data_augmentation:  # If data augmentation testing is enabled
            _runtime.generate_augmentation_tsne_visualization(
                file, df_original_cleaned, None, None, "original_only", config=config
            )  # Generate t-SNE visualization for original data only

        total_steps = 1 + (
            len(augmentation_ratios) if test_data_augmentation else 0
        )  # Calculate total evaluation steps
        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[1/{total_steps}] Evaluating on"
            f" ORIGINAL data{_runtime.Style.RESET_ALL}"
        )  # Print progress message with total step count
        results_original = _runtime.evaluate_on_dataset(
            file,
            df_original_cleaned,
            feature_names,
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            base_models,
            data_source_label="Original",
            hyperparams_map=hp_params_map,
            experiment_id=original_experiment_id,
            experiment_mode="original_only",
            augmentation_ratio=None,
            execution_mode_str="separate_files",
            attack_types_combined=None,
            config=config,
            extra_trees_selected_features=extra_trees_selected_features,
        )  # Evaluate on original data with experiment traceability metadata and explicit config propagation

        original_results_list = list(results_original.values())  # Convert results dict to list
        _runtime.save_stacking_results(file, original_results_list, config=config)  # Save original results to CSV

        methods_cfg_local = config.get("stacking", {}).get("methods", {})  # Retrieve method toggles from config
        enable_automl = methods_cfg_local.get("automl", True)  # Resolve AutoML toggle from stacking methods config
        if enable_automl:  # If AutoML pipeline is enabled
            print(
                f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[DEBUG] AutoML pipeline is ENABLED."
                " Running AutoML for separate files evaluation dataset:"
                f" {_runtime.os.path.basename(file)}{_runtime.Style.RESET_ALL}"
            )  # Log AutoML execution start
            _runtime.run_automl_pipeline(file, df_original_cleaned, feature_names, config=config)  # Run AutoML pipeline
        else:  # AutoML pipeline is disabled via method toggle
            print(
                f"{_runtime.BackgroundColors.YELLOW}[DEBUG] AutoML pipeline is DISABLED"
                f" (stacking.methods.automl=false). Skipping AutoML for {_runtime.os.path.basename(file)}. Enable via"
                f" config or --enable-automl flag.{_runtime.Style.RESET_ALL}"
            )  # Log AutoML skip reason

        if test_data_augmentation:  # If data augmentation testing is enabled
            _runtime.process_augmented_data_evaluation(
                file,
                df_original_cleaned,
                feature_names,
                ga_selected_features,
                pca_n_components,
                rfe_selected_features,
                extra_trees_selected_features,
                base_models,
                hp_params_map,
                results_original,
                config=config,
            )  # Process augmented data evaluation workflow
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_single_ratio_experiment(
    file,
    df_original_cleaned,
    df_augmented_cleaned,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    base_models,
    hp_params_map,
    ratio,
    ratio_idx,
    total_ratios,
    config=None,
    *,
    _runtime,
):
    """
    Executes a single ratio-based augmentation experiment by sampling, visualizing, and evaluating.

    :param file: Original file path
    :param df_original_cleaned: Cleaned original dataframe
    :param df_augmented_cleaned: Cleaned augmented dataframe to sample from
    :param feature_names: List of feature names
    :param ga_selected_features: Features selected by genetic algorithm
    :param pca_n_components: Number of PCA components
    :param rfe_selected_features: Features selected by RFE
    :param base_models: Dictionary of base models
    :param hp_params_map: Hyperparameters mapping
    :param ratio: Current augmentation ratio (float between 0 and 1)
    :param ratio_idx: Current ratio index (1-based) for progress display
    :param total_ratios: Total number of ratios being evaluated
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Results list from evaluate_on_dataset, or None if sampling fails
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        ratio_pct = int(ratio * 100)  # Convert float ratio to integer percentage for display
        experiment_id = _runtime.generate_experiment_id(
            file, "original_training_augmented_training", ratio
        )  # Generate unique experiment ID for this ratio

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[{ratio_idx}/{total_ratios}] Training"
            f" new models with Augmented@{ratio_pct}% samples{_runtime.Style.RESET_ALL}"
        )  # Print progress indicator for current ratio experiment
        df_sampled = (
            df_augmented_cleaned  # Defer deterministic per-class sampling until fixed original training counts exist.
        )

        if df_sampled is None or df_sampled.empty:  # If sampling returned no valid data
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Could not sample augmented data at ratio {ratio}. Skipping"
                f" this ratio.{_runtime.Style.RESET_ALL}"
            )  # Print warning about sampling failure
            return None  # Signal caller to skip this ratio

        data_source_label = (  # Build descriptive augmented-training label for CSV traceability
            f"TrainingAugmented@{ratio_pct}%"
        )

        print(
            f"{_runtime.BackgroundColors.GREEN}Selecting synthetic training rows per original training class at"
            f" {_runtime.BackgroundColors.CYAN}{ratio_pct}%{_runtime.Style.RESET_ALL}"
        )  # Print train-time augmentation methodology.

        _runtime.generate_augmentation_tsne_visualization(
            file, df_original_cleaned, df_sampled, ratio, "original_training_augmented_training", config=config
        )  # Generate t-SNE visualization for this training augmentation ratio.

        results_ratio = _runtime.evaluate_on_dataset(
            file,
            df_original_cleaned,
            feature_names,
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            base_models,
            data_source_label=data_source_label,
            hyperparams_map=hp_params_map,
            experiment_id=experiment_id,
            experiment_mode="original_training_augmented_training",
            augmentation_ratio=ratio,
            execution_mode_str="separate_files",
            attack_types_combined=None,
            df_augmented_for_training=df_sampled,
            config=config,
            extra_trees_selected_features=extra_trees_selected_features,
        )  # Train new classifiers on augmented training data and evaluate fixed original test data.

        del df_sampled  # Release sampled augmented data to free memory after evaluation
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from sampled data

        return results_ratio  # Return the evaluation results for this ratio
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def load_and_preprocess_dataset(
    file,
    combined_df,
    config=None,
    *,
    _runtime,
):
    """
    Loads and preprocesses a dataset file or uses combined dataframe.

    :param file: File path to load or "combined" keyword
    :param combined_df: Pre-combined dataframe (used if file == "combined")
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (df_cleaned, feature_names) or (None, None) if loading/preprocessing fails
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Loading and preprocessing dataset:"
            f" {_runtime.BackgroundColors.CYAN}{file}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        if file == "combined":  # If using combined dataset
            df_original = combined_df  # Use the pre-combined dataframe
        else:  # Otherwise load from file
            df_original = _runtime.load_dataset(file, config=config)  # Load the original dataset

        if df_original is None:  # If the dataset failed to load
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.RED}Failed to load dataset from:"
                f" {_runtime.BackgroundColors.CYAN}{file}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Output the failure message
            return (None, None)  # Return None tuple

        df_cleaned = _runtime.preprocess_dataframe(
            df_original, remove_zero_variance=True, config=config
        )  # Always remove zero-variance features before separate-file evaluation.

        if df_cleaned is None or df_cleaned.empty:  # If the DataFrame is None or empty after preprocessing
            print(
                f"{_runtime.BackgroundColors.RED}Dataset"
                f" {_runtime.BackgroundColors.CYAN}{file}{_runtime.BackgroundColors.RED} empty after preprocessing."
                f" Skipping.{_runtime.Style.RESET_ALL}"
            )  # Output error message
            return (None, None)  # Return None tuple

        feature_names = _runtime.feature_columns_without_lstm_metadata(
            df_cleaned.iloc[:, :-1].select_dtypes(include=_runtime.np.number).columns.tolist()
        )  # Preserve ordered numeric features excluding reserved sequence metadata.

        return (df_cleaned, feature_names)  # Return cleaned dataframe and feature names
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
