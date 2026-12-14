"""Explainability pipeline implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from utils.lstm_sequences import SequenceWindows
from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion


def save_shap_summary_and_bar_plots(
    shap_values_summary,
    X_test_sampled,
    feature_names,
    output_dir,
    dataset_name,
    model_name,
    max_display,
    feature_set=None,
    explainer_name=None,
    shape_metadata=None,
    model_class_count=None,
    config=None,
    *,
    _runtime,
):
    """
    Saves SHAP summary and bar plots to the output directory.

    :param shap_values_summary: SHAP values array used for plot generation
    :param X_test_sampled: Sampled test features for plot background data
    :param feature_names: List of feature names for axis labels
    :param output_dir: Directory path where plots will be saved
    :param dataset_name: Dataset name used in output filenames
    :param model_name: Model name used in output filenames
    :param max_display: Maximum number of features to display in each plot
    :return: None
    """

    try:
        shap_array = _runtime.np.asarray(
            shap_values_summary
        )  # Normalize the already-aggregated plot input without changing its axes.
        sampled_array = _runtime.np.asarray(
            X_test_sampled
        )  # Normalize sampled features for exact invariant checks and SHAP plotting.
        feature_names_to_use = (
            list(feature_names) if feature_names is not None else []
        )  # Snapshot ordered feature labels without truncation or synthesis.
        if shap_array.ndim != 2 or sampled_array.ndim != 2:  # Both plotting inputs must use samples-by-features layout.
            raise ValueError(
                f"SHAP plotting requires 2D arrays; normalized_shap={shap_array.shape},"
                f" sampled_features={sampled_array.shape}"
            )
        if (
            shap_array.shape[0] != sampled_array.shape[0]
        ):  # Preserve sample order and count between explanations and feature values.
            raise ValueError(
                f"SHAP plotting sample mismatch: normalized_shap={shap_array.shape},"
                f" sampled_features={sampled_array.shape}"
            )
        invariant_counts = (
            int(shap_array.shape[1]),
            int(sampled_array.shape[1]),
            len(feature_names_to_use),
        )  # Capture the mandatory feature-axis invariant.
        if (
            invariant_counts[0] != invariant_counts[1] or invariant_counts[1] != invariant_counts[2]
        ):  # Never call SHAP plotting with misaligned inputs.
            raise ValueError(
                f"SHAP plotting feature invariant failed: normalized_shap_features={invariant_counts[0]},"
                f" sampled_feature_columns={invariant_counts[1]}, feature_names={invariant_counts[2]}"
            )
        metadata = shape_metadata or {}  # Use normalization metadata when supplied by the SHAP generation path.
        aggregation = metadata.get(
            "aggregation", "unknown"
        )  # Resolve selected output handling for logs and plot labels.
        output_count = metadata.get("output_count", "unknown")  # Resolve normalized output count for diagnostics.

        def log_plot_invariant(plot_name):  # Emit concise proof immediately before each SHAP plotting call.
            shape_message = (  # Build the complete invariant proof once.
                f"[SHAP SHAPE] classifier={model_name} | feature_set={feature_set or 'unknown'} | plot={plot_name} |"
                f" explainer={explainer_name or 'unknown'} | raw_type={metadata.get('raw_type', 'unknown')} |"
                f" raw_shape={metadata.get('raw_shape', 'unknown')} |"
                f" canonical_shape={getattr(metadata.get('values_by_output'), 'shape', 'unknown')} |"
                f" normalized_shape={shap_array.shape} | sampled_features_shape={sampled_array.shape} |"
                f" feature_names={len(feature_names_to_use)} |"
                f" model_classes={model_class_count if model_class_count is not None else 'unknown'} |"
                f" shap_outputs={output_count} | aggregation={aggregation} |"
                f" invariant={invariant_counts[0]}=={invariant_counts[1]}=={invariant_counts[2]}"
            )
            _runtime.verbose_output(
                shape_message,
                shape_message,
                config=config,
            )  # Log all required shape and output-selection evidence in one line regardless of verbosity mode.

        try:  # Attempt to create SHAP summary plot
            _runtime.plt.figure()  # Create new figure for summary plot
            log_plot_invariant("summary")  # Prove exact alignment immediately before invoking SHAP.
            _runtime.shap.summary_plot(
                shap_array, sampled_array, feature_names=feature_names_to_use, max_display=max_display, show=False
            )  # Create summary plot with strictly aligned feature names
            if (
                aggregation == "macro_mean_absolute_across_all_outputs"
            ):  # Make the non-directional multiclass aggregation explicit in the artifact itself.
                _runtime.plt.title(
                    f"Mean absolute SHAP magnitude across {output_count} outputs"
                )  # Document macro output aggregation on the summary plot.
            summary_plot_path = _runtime.os.path.join(
                output_dir, f"{dataset_name}_{model_name}_shap_summary.png"
            )  # Build summary plot file path
            _runtime.plt.tight_layout()  # Adjust layout for tight fit

            _runtime.ensure_figure_min_4k_and_save(
                fig=_runtime.plt.gcf(), path=summary_plot_path, dpi=300, bbox_inches='tight'
            )  # Save with minimum 4K resolution
            _runtime.plt.close()  # Close summary figure
        except Exception:  # If summary plot generation fails
            _runtime.plt.close()  # Close figure to avoid resource leak
            raise  # Re-raise with the original traceback so the outer handler can notify via Telegram

        try:  # Attempt to create SHAP bar plot
            _runtime.plt.figure()  # Create new figure for bar plot
            log_plot_invariant("bar")  # Prove exact alignment immediately before invoking SHAP.
            _runtime.shap.summary_plot(
                shap_array,
                sampled_array,
                feature_names=feature_names_to_use,
                max_display=max_display,
                plot_type="bar",
                show=False,
            )  # Create bar plot with strictly aligned feature names
            if (
                aggregation == "macro_mean_absolute_across_all_outputs"
            ):  # Keep multiclass semantics visible on the bar artifact.
                _runtime.plt.title(
                    f"Mean absolute SHAP magnitude across {output_count} outputs"
                )  # Document macro output aggregation on the bar plot.
            bar_plot_path = _runtime.os.path.join(
                output_dir, f"{dataset_name}_{model_name}_shap_bar.png"
            )  # Build bar plot file path
            _runtime.plt.tight_layout()  # Adjust layout for tight fit

            _runtime.ensure_figure_min_4k_and_save(
                fig=_runtime.plt.gcf(), path=bar_plot_path, dpi=300, bbox_inches='tight'
            )  # Save with minimum 4K resolution
            _runtime.plt.close()  # Close bar figure
        except Exception:  # If bar plot generation fails
            _runtime.plt.close()  # Close figure to avoid resource leak
            raise  # Re-raise with the original traceback so the outer handler can notify via Telegram
    except Exception as e:  # Handle unexpected errors
        print(str(e))  # Print the exception string for diagnostics
        _runtime.send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send exception details via Telegram if configured
        raise  # Re-raise the exception to preserve original behavior


def generate_shap_explanations(
    model,
    X_test,
    y_test,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    execution_mode,
    config=None,
    feature_set=None,
    *,
    _runtime,
):
    """
    Generate SHAP explanations for a trained model.

    :param model: Trained model object
    :param X_test: Test features (numpy array or DataFrame)
    :param y_test: Test labels
    :param feature_names: List of feature names
    :param output_dir: Directory to save SHAP outputs
    :param model_name: Name of the model for labeling
    :param dataset_name: Name of the dataset
    :param execution_mode: Execution mode string ('separate_files' or 'combined_files')
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary with SHAP values and summary metrics or None if failed
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        try:  # Attempt to generate SHAP explanations
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Generating SHAP explanations for"
                f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log SHAP generation start

            shap_config = config.get("explainability", {})  # Get explainability config
            max_samples = shap_config.get("shap_max_samples", 100)  # Max samples for SHAP computation
            max_display = shap_config.get("max_display_features", 20)  # Max features to display
            random_state = shap_config.get("random_state", 42)  # Random state for sampling

            _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

            X_test_sampled, y_test_sampled = _runtime.sample_shap_test_data(
                X_test, y_test, max_samples, random_state
            )  # Sample test data for SHAP computation

            provided_feature_names = (
                list(feature_names) if feature_names is not None else []
            )  # Snapshot caller metadata before resolving DataFrame labels.
            if hasattr(X_test_sampled, 'columns'):  # If sampled data is a pandas DataFrame
                sampled_feature_names = list(
                    X_test_sampled.columns
                )  # Extract feature names from DataFrame columns to ensure exact ordering
                if (
                    provided_feature_names and provided_feature_names != sampled_feature_names
                ):  # Reject stale metadata instead of overriding ordered DataFrame columns silently.
                    raise ValueError(
                        "SHAP feature order mismatch between provided names and sampled DataFrame columns:"
                        f" provided={provided_feature_names}, sampled={sampled_feature_names}"
                    )
                X_test_for_shap = X_test_sampled.to_numpy(
                    copy=False
                )  # Convert DataFrame to a no-copy numpy view for SHAP where possible
            else:  # If sampled data is numpy array-like
                X_test_for_shap = _runtime.np.asarray(
                    X_test_sampled
                )  # Use a dimension-preserving numpy representation for SHAP computations
                sampled_feature_names = (
                    provided_feature_names
                    if provided_feature_names
                    else ([f"f{i}" for i in range(X_test_for_shap.shape[1])] if X_test_for_shap.ndim == 2 else [])
                )  # Generate names only when caller metadata is genuinely unavailable.

            if X_test_for_shap.ndim != 2:  # SHAP explainers in this repository require samples-by-features input.
                raise ValueError(f"SHAP sampled feature data must be 2D; received shape {X_test_for_shap.shape}")
            if (
                len(sampled_feature_names) != X_test_for_shap.shape[1]
            ):  # Preserve exact feature identity rather than truncating or extending names.
                raise ValueError(
                    f"SHAP sampled feature mismatch: data has {X_test_for_shap.shape[1]} columns but feature names have"
                    f" {len(sampled_feature_names)} entries"
                )

            if hasattr(X_test_for_shap, 'size') and X_test_for_shap.size == 0:  # Verify sampled data is not empty
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}No data available for SHAP explanations for"
                    f" {model_name}.{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Log empty data situation
                return None  # Return None when there is nothing to explain

            if _runtime.np.isnan(_runtime.np.sum(X_test_for_shap)) or _runtime.np.isinf(
                _runtime.np.sum(X_test_for_shap)
            ):  # Detect NaN or infinite entries in numeric array
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}NaN/Inf detected in SHAP input data for {model_name}; skipping"
                    f" SHAP.{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Log problematic data state
                return None  # Return None to avoid SHAP failures when data invalid

            explainer = _runtime.select_shap_explainer(
                model, X_test_sampled, random_state
            )  # Select the appropriate SHAP explainer based on model type
            explainer_name = (
                explainer.__class__.__name__
            )  # Resolve explainer class name for logging, Telegram, and progress context.
            progress_desc = _runtime.build_shap_progress_description(
                model_name, dataset_name, explainer_name
            )  # Build contextual SHAP progress-bar description from execution metadata.
            progress_phase = (  # Build concise SHAP progress postfix from available execution metadata.
                f"samples={len(X_test_for_shap)} | mode={execution_mode}"
            )

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Using"
                f" {_runtime.BackgroundColors.CYAN}{explainer_name}{_runtime.BackgroundColors.GREEN} for SHAP on"
                f" {_runtime.BackgroundColors.CYAN}{len(X_test_for_shap)}{_runtime.BackgroundColors.GREEN} sampled rows"
                f" from {_runtime.BackgroundColors.CYAN}{dataset_name}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log the resolved SHAP explainer and sampled row count before computation.
            _runtime.send_telegram_message(
                _runtime.TELEGRAM_BOT,
                f"Starting SHAP explanations for {dataset_name} - {model_name} using {explainer_name} on"
                f" {len(X_test_for_shap)} sample(s)",
            )  # Notify Telegram that SHAP computation is starting with available execution context.

            shap_values = _runtime.compute_shap_values_with_context(
                explainer,
                X_test_for_shap,
                progress_desc,
                progress_phase,
                # Compute SHAP values using the prepared numpy input while preserving SHAP math and improving progress
                # context.
            )

            model_class_count = _runtime.resolve_model_class_count(
                model
            )  # Resolve fitted class count for shape disambiguation and plot diagnostics.
            shap_normalization = _runtime.normalize_shap_output(
                shap_values, X_test_for_shap.shape[0], X_test_for_shap.shape[1], n_model_outputs=model_class_count
            )  # Normalize every supported SHAP representation without model-specific transposes.
            shap_values_summary = shap_normalization[
                "normalized_values"
            ]  # Use the strict samples-by-features plotting representation.

            _runtime.save_shap_summary_and_bar_plots(
                shap_values_summary,
                X_test_for_shap,
                sampled_feature_names,
                output_dir,
                dataset_name,
                model_name,
                max_display,
                feature_set=feature_set,
                explainer_name=explainer_name,
                shape_metadata=shap_normalization,
                model_class_count=model_class_count,
                config=config,
            )  # Save both SHAP plots only after proving the feature-axis invariant.

            shap_importance = _runtime.aggregate_mean_shap_importance(
                shap_values_summary, sampled_feature_names
            )  # Aggregate mean absolute SHAP values into a feature importance dictionary

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}SHAP explanations saved to"
                f" {_runtime.BackgroundColors.CYAN}{output_dir}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log SHAP completion
            _runtime.send_telegram_message(
                _runtime.TELEGRAM_BOT,
                f"Finished SHAP explanations for {dataset_name} - {model_name} using {explainer_name}; outputs saved to"
                f" {output_dir}",
            )  # Notify Telegram that SHAP computation finished successfully with available execution context.

            return {
                "shap_importance": shap_importance,
                "shap_values": shap_values,
                "shap_values_by_output": shap_normalization["values_by_output"],
                "normalized_shap_values": shap_values_summary,
                "shap_output_aggregation": shap_normalization["aggregation"],
            }  # Return raw, lossless canonical, and plot-normalized SHAP results.

        except ImportError:  # If SHAP not installed
            print(
                f"{_runtime.BackgroundColors.YELLOW}SHAP library not installed. Skipping SHAP explanations. Install"
                f" with: pip install shap{_runtime.Style.RESET_ALL}"
            )  # Warn user about missing dependency
            return None  # Return None
        except Exception as e:  # If any other error
            _exit_if_coordinator_memory_exhaustion()
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Failed to generate SHAP explanations for {model_name}:"
                f" {e}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log error
            return None  # Return None
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def generate_lime_explanations(
    model,
    X_test,
    y_test,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    execution_mode,
    config=None,
    *,
    _runtime,
):
    """
    Generate LIME explanations for a trained model.

    :param model: Trained model object
    :param X_test: Test features (numpy array or DataFrame)
    :param y_test: Test labels
    :param feature_names: List of feature names
    :param output_dir: Directory to save LIME outputs
    :param model_name: Name of the model for labeling
    :param dataset_name: Name of the dataset
    :param execution_mode: Execution mode string ('separate_files' or 'combined_files')
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary with LIME explanations or None if failed
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        try:  # Attempt to generate LIME explanations
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Generating LIME explanations for"
                f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log LIME generation start

            lime_config = config.get("explainability", {})  # Get explainability config
            num_features = lime_config.get("lime_num_features", 10)  # Number of features in explanation
            num_samples = lime_config.get("lime_num_samples", 1000)  # Number of samples for LIME
            random_state = lime_config.get("random_state", 42)  # Random state for sampling

            _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

            mode = "classification"  # Default mode
            class_names = [str(c) for c in _runtime.np.unique(y_test)]  # Get class names

            # Prepare feature names to match X_test columns exactly for LIME
            if hasattr(X_test, 'shape') and hasattr(feature_names, '__len__') and X_test.shape[1] == len(feature_names):
                lime_feature_names = feature_names  # Use provided feature_names when they exactly match X_test columns
            elif hasattr(X_test, 'columns'):
                lime_feature_names = list(X_test.columns)  # Extract feature names from DataFrame columns when available
            else:
                lime_feature_names = (
                    feature_names[: X_test.shape[1]]
                    if hasattr(feature_names, '__len__')
                    else [f"f{i}" for i in range(X_test.shape[1])]
                )  # Defensive fallback feature names

            explainer = _runtime.LimeTabularExplainer(
                X_test, feature_names=lime_feature_names, class_names=class_names, mode=mode, random_state=random_state
            )  # Initialize LIME explainer

            predictor_fn = _runtime.get_shap_prediction_function(model)  # Resolve prediction function for LIME usage

            rng = _runtime.np.random.default_rng(random_state)  # Create explicit RNG to avoid global seeding
            num_instances_to_explain = min(5, len(X_test))  # Explain up to 5 instances
            instance_indices = rng.choice(
                len(X_test), size=num_instances_to_explain, replace=False
            )  # Sample indices reproducibly

            lime_explanations = []  # List to store LIME explanations

            for idx in instance_indices:  # For each instance to explain
                instance = X_test[idx]  # Get instance
                explanation = explainer.explain_instance(
                    instance, predictor_fn, num_features=num_features, num_samples=num_samples
                )  # Generate LIME explanation using resolved prediction function

                try:  # Try to save explanation figure
                    explanation.as_pyplot_figure()  # Get matplotlib figure
                    explanation_plot_path = _runtime.os.path.join(
                        output_dir, f"{dataset_name}_{model_name}_lime_instance_{idx}.png"
                    )  # Build plot path
                    _runtime.plt.tight_layout()  # Adjust layout

                    _runtime.ensure_figure_min_4k_and_save(
                        fig=_runtime.plt.gcf(), path=explanation_plot_path, dpi=300, bbox_inches='tight'
                    )  # Save plot
                    _runtime.plt.close()  # Close plot
                except Exception:  # If plot save fails
                    _exit_if_coordinator_memory_exhaustion()
                    _runtime.plt.close()  # Close plot

                lime_explanations.append(explanation.as_list())  # Store explanation as list

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}LIME explanations saved to"
                f" {_runtime.BackgroundColors.CYAN}{output_dir}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log LIME completion

            return {"lime_explanations": lime_explanations}  # Return LIME results

        except ImportError:  # If LIME not installed
            print(
                f"{_runtime.BackgroundColors.YELLOW}LIME library not installed. Skipping LIME explanations. Install"
                f" with: pip install lime{_runtime.Style.RESET_ALL}"
            )  # Warn user
            return None  # Return None
        except Exception as e:  # If any other error
            _exit_if_coordinator_memory_exhaustion()
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Failed to generate LIME explanations for {model_name}:"
                f" {e}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log error
            return None  # Return None
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def generate_permutation_importance(
    model,
    X_test,
    y_test,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    config=None,
    *,
    _runtime,
):
    """
    Generate permutation feature importance for a trained model.

    :param model: Trained model object
    :param X_test: Test features (numpy array or DataFrame)
    :param y_test: Test labels
    :param feature_names: List of feature names
    :param output_dir: Directory to save permutation importance outputs
    :param model_name: Name of the model for labeling
    :param dataset_name: Name of the dataset
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary with permutation importance or None if failed
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        try:  # Attempt to generate permutation importance
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Computing permutation importance for"
                f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log permutation importance computation start

            explainer_config = config.get("explainability", {})  # Get explainability config
            random_state = explainer_config.get("random_state", 42)  # Random state for permutation
            perm_max_samples = explainer_config.get(
                "perm_max_samples", 5000
            )  # Cap test samples to prevent OOM on large datasets

            _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

            X_test_perm, y_test_perm = _runtime.sample_shap_test_data(
                X_test, y_test, perm_max_samples, random_state
            )  # Sample test data to bounded size to prevent OOM during permutation importance

            perm_importance = _runtime.permutation_importance(
                model,
                X_test_perm,  # Use sampled subset to prevent OOM on datasets with tens of millions of rows
                y_test_perm,  # Use labels aligned to sampled subset
                n_repeats=10,
                random_state=random_state,
                # Force single-threaded execution to prevent nested parallelism explosion with tree ensemble models
                n_jobs=1,
            )  # Compute permutation importance

            importances_mean = perm_importance['importances_mean']  # Extract mean importances from Bunch
            importances_std = perm_importance['importances_std']  # Extract std importances from Bunch
            sorted_indices = importances_mean.argsort()[::-1]  # Sort indices by descending importance
            sorted_features = [feature_names[i] for i in sorted_indices]  # Get sorted feature names
            sorted_importances = importances_mean[sorted_indices]  # Get sorted importances
            sorted_std = importances_std[sorted_indices]  # Get sorted standard deviations

            importance_dict = {}  # Initialize importance dictionary
            for feat, imp, std in zip(sorted_features, sorted_importances, sorted_std):  # For each feature
                importance_dict[feat] = {"mean": float(imp), "std": float(std)}  # Store importance and std

            resolved_fig = None  # Initialize resolved_fig to None before plotting to ensure it's defined for cleanup
            try:  # Try to create bar plot
                max_display = explainer_config.get("max_display_features", 20)  # Max features to display
                display_count = min(max_display, len(sorted_features))  # Number of features to display

                resolved_fig = None  # Initialize resolved_fig to None for proper exception handling
                _runtime.plt.figure(figsize=(10, max(6, display_count * 0.3)))  # Create figure with dynamic height
                resolved_fig = (
                    _runtime.plt.gcf()
                )  # Get the current figure to ensure we can close it in case of exceptions
                y_pos = _runtime.np.arange(display_count)  # Y positions for bars
                _runtime.plt.barh(
                    y_pos,
                    sorted_importances[:display_count],
                    xerr=sorted_std[:display_count],
                    align='center',
                    alpha=0.7,
                    color='steelblue',
                )  # Create horizontal bar plot with error bars
                _runtime.plt.yticks(y_pos, sorted_features[:display_count])  # Set Y-axis labels
                _runtime.plt.xlabel('Permutation Importance', fontsize=12)  # Set X-axis label
                _runtime.plt.ylabel('Features', fontsize=12)  # Set Y-axis label
                _runtime.plt.title(f'Permutation Importance - {model_name}\n{dataset_name}', fontsize=14)  # Set title
                _runtime.plt.grid(axis='x', alpha=0.3)  # Add X-axis grid
                _runtime.plt.tight_layout()  # Adjust layout
                perm_plot_path = _runtime.os.path.join(
                    output_dir, f"{dataset_name}_{model_name}_permutation_importance.png"
                )  # Build plot path
                try:  # Ensure figure has at least 4k pixels before saving
                    resolved_fig.savefig(perm_plot_path, dpi=300, bbox_inches='tight')  # Save plot
                finally:  # Attempt to close the exact figure to free memory
                    _runtime.plt.close(resolved_fig)  # Close the exact figure to free memory
            except Exception:  # If plot fails
                _exit_if_coordinator_memory_exhaustion()
                try:  # Attempt to close any figure that might be open to free memory
                    if resolved_fig is not None:  # If we have a reference to the figure, close it
                        _runtime.plt.close(resolved_fig)  # Close the exact figure to free memory
                except Exception:  # If closing the figure fails, just pass
                    _exit_if_coordinator_memory_exhaustion()
                    pass  # If plot creation or saving fails, we ignore the error and continue without the plot

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Permutation importance saved to"
                f" {_runtime.BackgroundColors.CYAN}{output_dir}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log permutation importance completion

            return {"permutation_importance": importance_dict}  # Return permutation importance results

        except Exception as e:  # If any error
            _exit_if_coordinator_memory_exhaustion()
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Failed to compute permutation importance for {model_name}:"
                f" {e}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log error
            return None  # Return None
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_linear_model_importance(
    model,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    config=None,
    *,
    _runtime,
):
    """
    Extracts feature importances from linear models using the coef_ attribute as a proxy for importance.

    :param model: Trained linear model with a coef_ attribute
    :param feature_names: List of feature names corresponding to model input columns
    :param output_dir: Directory path where output artifacts will be created
    :param model_name: Name of the model used in log messages and file names
    :param dataset_name: Name of the dataset used in log messages and file names
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary with key 'model_importance' mapping feature names to absolute coefficient scores
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Extracting coefficients as feature importance for"
            f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log linear model importance extraction start

        _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists before writing

        coef = model.coef_  # Read coefficient array from the linear model
        if len(coef.shape) > 1:  # Combined files evaluation models have a 2D coefficient matrix
            importances = _runtime.np.abs(coef).mean(axis=0)  # Average absolute coefficients across all classes
        else:  # Separate files evaluation models have a 1D coefficient array
            importances = _runtime.np.abs(
                coef[0] if coef.ndim > 1 else coef
            )  # Use absolute values of the single coefficient vector

        sorted_indices = _runtime.np.argsort(importances)[
            ::-1
        ]  # Sort indices from highest to lowest absolute coefficient
        sorted_features = [feature_names[i] for i in sorted_indices]  # Reorder feature names by descending importance
        sorted_importances = importances[sorted_indices]  # Reorder importance values by descending importance

        importance_dict = dict(zip(sorted_features, sorted_importances.tolist()))  # Build feature-name-to-score mapping

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Model coefficients saved as importance for"
            f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log successful extraction completion

        return {"model_importance": importance_dict}  # Return the importance dictionary
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_tree_based_importance(
    model,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    config=None,
    *,
    _runtime,
):
    """
    Extracts and plots feature importances from tree-based models using the feature_importances_ attribute.

    :param model: Trained tree-based model with a feature_importances_ attribute
    :param feature_names: List of feature names corresponding to model input columns
    :param output_dir: Directory path where the importance bar plot will be saved
    :param model_name: Name of the model used in plot titles and file names
    :param dataset_name: Name of the dataset used in plot titles and file names
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary with key 'model_importance' mapping feature names to importance scores
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Extracting built-in feature importance for"
            f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log tree-based importance extraction start

        _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists before writing

        importances = model.feature_importances_  # Read raw importance scores from the model
        sorted_indices = _runtime.np.argsort(importances)[::-1]  # Sort indices from highest to lowest importance
        sorted_features = [feature_names[i] for i in sorted_indices]  # Reorder feature names by descending importance
        sorted_importances = importances[sorted_indices]  # Reorder importance values by descending importance

        importance_dict = dict(zip(sorted_features, sorted_importances.tolist()))  # Build feature-name-to-score mapping

        try:  # Attempt to generate the importance bar plot
            explainer_config = config.get("explainability", {})  # Read explainability section from config
            max_display = explainer_config.get("max_display_features", 20)  # Maximum features shown in the plot
            display_count = min(max_display, len(sorted_features))  # Clamp display count to available features

            _runtime.plt.figure(
                figsize=(10, max(6, display_count * 0.3))
            )  # Create figure sized relative to feature count
            y_pos = _runtime.np.arange(display_count)  # Compute bar Y-axis positions
            _runtime.plt.barh(
                y_pos, sorted_importances[:display_count], align='center', alpha=0.7, color='forestgreen'
            )  # Draw horizontal bars
            _runtime.plt.yticks(y_pos, sorted_features[:display_count])  # Label Y-axis with feature names
            _runtime.plt.xlabel('Feature Importance', fontsize=12)  # Label X-axis
            _runtime.plt.ylabel('Features', fontsize=12)  # Label Y-axis
            _runtime.plt.title(
                f'Model Feature Importance - {model_name}\n{dataset_name}', fontsize=14
            )  # Set descriptive title
            _runtime.plt.grid(axis='x', alpha=0.3)  # Add subtle X-axis grid lines
            _runtime.plt.tight_layout()  # Adjust figure padding
            importance_plot_path = _runtime.os.path.join(
                output_dir, f"{dataset_name}_{model_name}_feature_importance.png"
            )  # Construct output file path
            _runtime.ensure_figure_min_4k_and_save(
                fig=_runtime.plt.gcf(), path=importance_plot_path, dpi=300, bbox_inches='tight'
            )  # Save plot with minimum 4K resolution
            _runtime.plt.close()  # Release figure resources
        except Exception:  # If plot generation fails
            _exit_if_coordinator_memory_exhaustion()
            _runtime.plt.close()  # Close figure to avoid resource leak

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Model feature importance saved to"
            f" {_runtime.BackgroundColors.CYAN}{output_dir}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log successful extraction and plot save

        return {"model_importance": importance_dict}  # Return the importance dictionary
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_model_feature_importance(
    model,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    config=None,
    *,
    _runtime,
):
    """
    Extract built-in feature importance from model if supported.

    :param model: Trained model object
    :param feature_names: List of feature names
    :param output_dir: Directory to save feature importance outputs
    :param model_name: Name of the model for labeling
    :param dataset_name: Name of the dataset
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary with feature importance or None if not supported
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        try:  # Attempt to extract feature importance
            model.__class__.__name__  # Get model class name

            if hasattr(model, 'feature_importances_'):  # If model has built-in feature importance
                return _runtime.extract_tree_based_importance(
                    model, feature_names, output_dir, model_name, dataset_name, config=config
                )  # Delegate to tree-based importance extractor

            elif hasattr(model, 'coef_'):  # If linear model with coefficients
                return _runtime.extract_linear_model_importance(
                    model, feature_names, output_dir, model_name, dataset_name, config=config
                )  # Delegate to linear coefficient importance extractor

            else:  # Model does not support feature importance
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}Model {model_name} does not support built-in feature"
                    f" importance{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Log unsupported model
                return None  # Return None

        except Exception as e:  # If any error
            _exit_if_coordinator_memory_exhaustion()
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Failed to extract feature importance for {model_name}:"
                f" {e}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log error
            return None  # Return None
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def generate_combined_importance_report(
    shap_result,
    lime_result,
    perm_result,
    model_result,
    feature_names,
    output_dir,
    model_name,
    dataset_name,
    config=None,
    *,
    _runtime,
):
    """
    Generate a combined importance report aggregating all explainability methods.

    :param shap_result: SHAP results dictionary or None
    :param lime_result: LIME results dictionary or None
    :param perm_result: Permutation importance results dictionary or None
    :param model_result: Model feature importance results dictionary or None
    :param feature_names: List of feature names
    :param output_dir: Directory to save combined report
    :param model_name: Name of the model for labeling
    :param dataset_name: Name of the dataset
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Path to saved report or None if failed
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        try:  # Attempt to generate combined report
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Generating combined importance report for"
                f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log report generation start

            _runtime.os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

            report_data = []  # List to store report rows

            for feature in feature_names:  # For each feature
                row = {"feature": feature}  # Initialize row with feature name

                if shap_result and "shap_importance" in shap_result:  # If SHAP results available
                    row["shap_importance"] = shap_result["shap_importance"].get(feature, 0.0)  # Get SHAP importance
                else:  # If SHAP not available
                    row["shap_importance"] = _runtime.np.nan  # Set to NaN

                if perm_result and "permutation_importance" in perm_result:  # If permutation results available
                    perm_dict = perm_result["permutation_importance"].get(
                        feature, {}
                    )  # Get permutation dict for feature
                    row["permutation_importance_mean"] = perm_dict.get("mean", _runtime.np.nan)  # Get mean importance
                    row["permutation_importance_std"] = perm_dict.get("std", _runtime.np.nan)  # Get std

                else:  # If permutation not available
                    row["permutation_importance_mean"] = _runtime.np.nan  # Set to NaN
                    row["permutation_importance_std"] = _runtime.np.nan  # Set to NaN

                if model_result and "model_importance" in model_result:  # If model importance available
                    row["model_importance"] = model_result["model_importance"].get(feature, 0.0)  # Get model importance
                else:  # If model importance not available
                    row["model_importance"] = _runtime.np.nan  # Set to NaN

                report_data.append(row)  # Add row to report data

            report_df = _runtime.pd.DataFrame(report_data)  # Create DataFrame from report data

            importance_cols = [
                col for col in report_df.columns if col != "feature" and "std" not in col
            ]  # Get importance columns
            if len(importance_cols) >= 2:  # If at least 2 importance methods available
                for col in importance_cols:  # For each importance column
                    report_df[f"{col}_rank"] = report_df[col].rank(ascending=False, na_option='bottom')  # Compute rank

                rank_cols = [f"{col}_rank" for col in importance_cols]  # Get rank column names
                report_df["average_rank"] = report_df[rank_cols].mean(axis=1)  # Compute average rank
                report_df["rank_std"] = report_df[rank_cols].std(axis=1)  # Compute rank standard deviation
                report_df["consistency_score"] = 1.0 / (
                    1.0 + report_df["rank_std"]
                )  # Compute consistency score (higher = more consistent)

                report_df = report_df.sort_values("average_rank")  # Sort by average rank

            report_path = _runtime.os.path.join(
                output_dir, f"{dataset_name}_{model_name}_combined_importance.csv"
            )  # Build report path
            from utils.run_metadata import annotate_hardware

            report_df = annotate_hardware(report_df)
            _runtime.generate_csv_and_image(
                report_df, report_path, is_visualizable=True, index=False
            )  # Save report CSV and generate PNG image

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Combined importance report saved to"
                f" {_runtime.BackgroundColors.CYAN}{report_path}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log report completion

            return report_path  # Return path to saved report

        except Exception as e:  # If any error
            _exit_if_coordinator_memory_exhaustion()
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Failed to generate combined importance report for {model_name}:"
                f" {e}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log error
            return None  # Return None
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_explainability_pipeline(
    model,
    model_name,
    X_test,
    y_test,
    feature_names,
    dataset_file,
    feature_set,
    execution_mode,
    config=None,
    *,
    _runtime,
):
    """
    Run comprehensive explainability pipeline for a trained model.

    Generates SHAP, LIME, permutation importance, and combined reports.
    Only runs on ORIGINAL test data, never on augmented samples.

    :param model: Trained model object
    :param model_name: Name of the model for labeling
    :param X_test: Original test features (numpy array, NOT augmented)
    :param y_test: Original test labels (NOT augmented)
    :param feature_names: List of feature names
    :param dataset_file: Path to dataset file for output directory construction
    :param feature_set: Feature set name (e.g., "Full Features", "GA Features")
    :param execution_mode: Execution mode string ('separate_files' or 'combined_files')
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary with all explainability results or None if disabled
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        explainability_config = config.get("explainability", {})  # Get explainability config
        if not explainability_config.get("enabled", False):  # If explainability is disabled
            return None  # Return None immediately

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Running explainability pipeline for"
            f" {_runtime.BackgroundColors.CYAN}{model_name} - {feature_set}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log pipeline start

        dataset_label = _runtime.get_explainability_dataset_label(
            dataset_file, execution_mode, config
        )  # Build mode-aware dataset label
        output_subdir = explainability_config.get("output_subdir", "Explainability")  # Get output subdirectory name
        experiment_run = _runtime.get_current_experiment_run(
            config
        )  # Resolve run metadata for explainability output isolation.
        base_output_dir = (
            _runtime.Path(".") / output_subdir / execution_mode / dataset_label / f"Run_{experiment_run}"
        )  # Use relative path root and mode-aware label
        output_dir = (
            base_output_dir / feature_set.replace(" ", "_") / model_name.replace(" ", "_")
        )  # Build full output directory
        output_dir = str(output_dir)  # Convert Path to string
        _runtime.Path(output_dir).mkdir(parents=True, exist_ok=True)  # Ensure output directories exist before writing

        all_results = {}  # Dictionary to store all explainability results

        if explainability_config.get("shap", True):  # If SHAP is enabled
            shap_result = _runtime.generate_shap_explanations(
                model,
                X_test,
                y_test,
                feature_names,
                output_dir,
                model_name,
                dataset_label,
                execution_mode,
                config,
                feature_set=feature_set,
            )  # Generate SHAP explanations
            if shap_result:  # If SHAP results available
                all_results.update(shap_result)  # Add SHAP results to all results

        if explainability_config.get("lime", True):  # If LIME is enabled
            lime_result = _runtime.generate_lime_explanations(
                model, X_test, y_test, feature_names, output_dir, model_name, dataset_label, execution_mode, config
            )  # Generate LIME explanations
            if lime_result:  # If LIME results available
                all_results.update(lime_result)  # Add LIME results to all results

        if explainability_config.get("permutation_importance", True):  # If permutation importance is enabled
            perm_result = _runtime.generate_permutation_importance(
                model, X_test, y_test, feature_names, output_dir, model_name, dataset_label, config
            )  # Generate permutation importance
            if perm_result:  # If permutation results available
                all_results.update(perm_result)  # Add permutation results to all results

        if explainability_config.get("feature_importance", True):  # If feature importance extraction is enabled
            model_result = _runtime.extract_model_feature_importance(
                model, feature_names, output_dir, model_name, dataset_label, config
            )  # Extract model feature importance
            if model_result:  # If model importance available
                all_results.update(model_result)  # Add model importance to all results

        shap_res = all_results if "shap_importance" in all_results else None  # Get SHAP results or None
        lime_res = all_results if "lime_explanations" in all_results else None  # Get LIME results or None
        perm_res = all_results if "permutation_importance" in all_results else None  # Get permutation results or None
        model_res = all_results if "model_importance" in all_results else None  # Get model importance or None

        report_path = _runtime.generate_combined_importance_report(
            shap_res, lime_res, perm_res, model_res, feature_names, output_dir, model_name, dataset_label, config
        )  # Generate combined report
        if report_path:  # If report generated successfully
            all_results["combined_report_path"] = report_path  # Add report path to results

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Explainability pipeline completed for"
            f" {_runtime.BackgroundColors.CYAN}{model_name} - {feature_set}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log pipeline completion

        return all_results  # Return all explainability results
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def await_explainability_process_start(
    process_record,
    timeout_seconds,
    config,
    *,
    _runtime,
):
    """
    Wait for a child process to confirm explainability startup.

    :param process_record: Process record containing process and status queue.
    :param timeout_seconds: Maximum startup wait in seconds.
    :param config: Configuration dictionary used for logging.
    :return: Startup status dictionary.
    """

    process = process_record["process"]  # Read child process from process record.
    status_queue = process_record["status_queue"]  # Read child status queue from process record.
    deadline = _runtime.time.time() + float(timeout_seconds)  # Compute absolute startup deadline.
    while _runtime.time.time() < deadline:  # Wait until child startup succeeds, fails, or times out.
        try:  # Poll child status with a short timeout.
            status = status_queue.get(timeout=0.2)  # Wait briefly for a startup status message.
            process_record.setdefault("statuses", []).append(status)  # Preserve startup status for finalization logs.
            if status.get("status") == "started":  # Verify successful child startup status.
                return status  # Return startup status to the scheduler.
            if status.get("status") == "failure":  # Treat startup failure as unsafe asynchronous dispatch.
                raise RuntimeError(
                    f"Explainability child failed before startup confirmation for {process_record.get('model_name')}:"
                    f" {status.get('message')}"
                )  # Raise structured startup failure.
        except _runtime.queue_module.Empty:  # No status arrived during this poll interval.
            pass  # Continue waiting until deadline or process exit.
        if process.exitcode is not None:  # Detect child exit before startup confirmation.
            raise RuntimeError(
                f"Explainability child exited before startup confirmation for {process_record.get('model_name')} with"
                f" exitcode {process.exitcode}"
            )  # Raise failed startup status.
    raise TimeoutError(
        f"Explainability child did not confirm startup for {process_record.get('model_name')} within"
        f" {timeout_seconds:.1f}s"
    )  # Raise startup timeout.


def finalize_explainability_process_record(
    process_record,
    config,
    terminate,
    *,
    _runtime,
):
    """
    Join one explainability process and surface its final status.

    :param process_record: Process record containing process, queue, and metadata.
    :param config: Configuration dictionary used for logging.
    :param terminate: Whether to terminate a live child during abnormal shutdown.
    :return: None.
    """

    process = process_record["process"]  # Read child process from process record.
    model_name = process_record.get("model_name", "unknown")  # Resolve model name for logs.
    feature_set = process_record.get("feature_set", "unknown")  # Resolve feature set for logs.
    if terminate and process.is_alive():  # Terminate live child during abnormal shutdown.
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Terminating asynchronous explainability child PID"
            f" {process.pid} for {model_name} - {feature_set}.{_runtime.Style.RESET_ALL}"
        )  # Log abnormal child termination.
        process.terminate()  # Ask the child process to terminate.
        process.join(timeout=_runtime.EXPLAINABILITY_PROCESS_JOIN_TIMEOUT_SECONDS)  # Wait briefly after terminate.
        if process.is_alive():  # Escalate only when the child ignored terminate.
            process.kill()  # Force-stop the child process.
            process.join(timeout=_runtime.EXPLAINABILITY_PROCESS_JOIN_TIMEOUT_SECONDS)  # Reap the force-stopped child.
    else:  # Normal finalization waits for child completion.
        while process.is_alive():  # Wait for explainability completion without busy waiting.
            process.join(
                timeout=_runtime.EXPLAINABILITY_PROCESS_JOIN_TIMEOUT_SECONDS
            )  # Reap progress in bounded intervals.
    process.join(timeout=0.0)  # Reap final process status after it has stopped.
    statuses = list(process_record.get("statuses", []))  # Start with statuses consumed during startup confirmation.
    statuses.extend(
        _runtime.drain_explainability_status_queue(process_record["status_queue"])
    )  # Add any completion or failure statuses.
    process_record["statuses"] = statuses  # Store complete statuses for diagnostics.
    exitcode = process.exitcode  # Read final child exit code.
    status_names = [str(status.get("status")) for status in statuses]  # Extract compact status names for logs.
    success_seen = any(
        status.get("status") == "success" for status in statuses
    )  # Detect successful explainability completion.
    failure_statuses = [
        status for status in statuses if status.get("status") == "failure"
    ]  # Collect structured child failures.
    _runtime.verbose_output(
        f"{_runtime.BackgroundColors.GREEN}[DEBUG] Explainability child finalized: model={model_name},"
        f" feature_set={feature_set}, pid={process.pid}, exitcode={exitcode},"
        f" statuses={status_names}{_runtime.Style.RESET_ALL}",
        config=config,
    )  # Log final child process status.
    try:  # Release queue feeder resources after draining statuses.
        process_record["status_queue"].close()  # Close the multiprocessing queue in the parent.
        process_record["status_queue"].join_thread()  # Join queue feeder resources.
    except Exception:  # Keep queue cleanup best-effort after child has ended.
        pass  # Preserve child failure reporting.
    try:  # Release Process resources after join.
        process.close()  # Close process object resources after reaping.
    except Exception:  # Keep process object cleanup best-effort.
        pass  # Preserve child failure reporting.
    if terminate:  # Abnormal shutdown cleanup should not mask the original program failure.
        return  # Return after cleanup during abnormal shutdown.
    if failure_statuses:  # Surface structured child failure during normal finalization.
        failure = failure_statuses[-1]  # Use the latest failure status for the error message.
        raise RuntimeError(
            f"Explainability child failed for {model_name} - {feature_set}: {failure.get('exception_type')}:"
            f" {failure.get('message')}"
        )  # Raise child failure before successful program completion.
    if exitcode not in (0, None):  # Surface nonzero child exit without a structured failure message.
        raise RuntimeError(
            f"Explainability child exited with code {exitcode} for {model_name} - {feature_set}"
        )  # Raise nonzero child exit.
    if not success_seen:  # Require explicit child success on normal finalization.
        raise RuntimeError(
            f"Explainability child ended without success status for {model_name} - {feature_set}"
        )  # Raise missing success status.


def start_explainability_process(
    model,
    model_name,
    X_test,
    y_test,
    feature_names,
    dataset_file,
    feature_set,
    execution_mode,
    config,
    *,
    _runtime,
):
    """
    Start one asynchronous explainability process after snapshotting inputs.

    :param model: Fitted model object from the completed classifier result.
    :param model_name: Model name used for labels and filenames.
    :param X_test: Test feature matrix for explainability.
    :param y_test: Test labels for explainability.
    :param feature_names: Feature names associated with the test feature matrix.
    :param dataset_file: Dataset file path used for output directory construction.
    :param feature_set: Feature set label used for output directory construction.
    :param execution_mode: Execution mode string used for output directory construction.
    :param config: Configuration dictionary used by explainability routines.
    :return: Process record for the started child process.
    """

    from utils.stacking.process_titles import base_title

    model_snapshot, X_test_snapshot, y_test_snapshot, feature_names_snapshot, config_snapshot = (
        _runtime.snapshot_explainability_inputs(model, X_test, y_test, feature_names, config)
    )  # Snapshot only explainability inputs before process dispatch.
    config_snapshot = _runtime.prepare_explainability_child_config(
        config_snapshot
    )  # Prepare child configuration without truncating logs.
    context = _runtime.mp.get_context(
        "spawn"
    )  # Use spawn context for deterministic process isolation across platforms.
    status_queue = context.Queue()  # Create a status queue owned by the same multiprocessing context.
    process = context.Process(
        target=_runtime.run_explainability_process,
        args=(
            status_queue,
            model_snapshot,
            model_name,
            X_test_snapshot,
            y_test_snapshot,
            feature_names_snapshot,
            dataset_file,
            feature_set,
            execution_mode,
            config_snapshot,
            base_title() or _runtime.CURRENT_RUNTIME_PROCESS_NAME,
        ),
        name=f"Explainability-{model_name}",
    )  # Build child process for existing explainability pipeline.
    process.daemon = False  # Keep child non-daemonic so it can finish artifact writes and queue status.
    process_record = {
        "process": process,
        "status_queue": status_queue,
        "model_name": model_name,
        "feature_set": feature_set,
        "statuses": [],
    }  # Build process record before startup.
    try:  # Ensure failed startup leaves no live child behind.
        process.start()  # Start the child process.
        if process.pid is None:  # Treat missing PID as failed startup.
            raise RuntimeError(
                f"Explainability child did not provide a PID for {model_name} - {feature_set}"
            )  # Raise unsafe startup status.
        start_status = _runtime.await_explainability_process_start(
            process_record, _runtime.EXPLAINABILITY_PROCESS_START_TIMEOUT_SECONDS, config
        )  # Wait for explicit child startup confirmation.
        process_record["started_status"] = start_status  # Store startup status for diagnostics.
        return process_record  # Return confirmed process record.
    except Exception:  # Reap any partially started child before synchronous fallback.
        try:  # Terminate partial child process if it is still alive.
            if process.is_alive():  # Verify process liveness before termination.
                process.terminate()  # Terminate unsafe partial child startup.
                process.join(
                    timeout=_runtime.EXPLAINABILITY_PROCESS_JOIN_TIMEOUT_SECONDS
                )  # Reap terminated partial child.
                if process.is_alive():  # Escalate if terminate did not stop the child.
                    process.kill()  # Force-stop unsafe partial child startup.
                    process.join(
                        timeout=_runtime.EXPLAINABILITY_PROCESS_JOIN_TIMEOUT_SECONDS
                    )  # Reap force-stopped partial child.
            else:  # Process already exited during startup failure.
                process.join(timeout=_runtime.EXPLAINABILITY_PROCESS_JOIN_TIMEOUT_SECONDS)  # Reap exited partial child.
        except Exception:  # Preserve original startup failure if cleanup fails.
            pass  # Preserve startup failure propagation.
        try:  # Release partial status queue resources.
            status_queue.close()  # Close partial startup status queue.
            status_queue.join_thread()  # Join partial startup queue feeder.
        except Exception:  # Preserve original startup failure if queue cleanup fails.
            pass  # Preserve startup failure propagation.
        try:  # Release partial Process resources after cleanup.
            process.close()  # Close partial child process object.
        except Exception:  # Preserve original startup failure if process close fails.
            pass  # Preserve startup failure propagation.
        raise  # Propagate startup failure to trigger synchronous fallback.


def schedule_explainability_job(
    model,
    model_name,
    X_test,
    y_test,
    feature_names,
    dataset_file,
    feature_set,
    execution_mode,
    config,
    experiment_mode,
    hyperparameters_enabled,
    training_ram_stats=None,
    *,
    _runtime,
):
    """
    Dispatch explainability after classifier result completion.

    :param model: Fitted model object from the completed classifier result.
    :param model_name: Model name used for labels and filenames.
    :param X_test: Test feature matrix for explainability.
    :param y_test: Test labels for explainability.
    :param feature_names: Feature names associated with the test feature matrix.
    :param dataset_file: Dataset file path used for output directory construction.
    :param feature_set: Feature set label used for output directory construction.
    :param execution_mode: Execution mode string used for output directory construction.
    :param config: Configuration dictionary used by explainability routines.
    :param experiment_mode: Experiment mode string controlling original-only explainability.
    :param hyperparameters_enabled: Whether this classifier result used optimized hyperparameters.
    :param training_ram_stats: RAM statistics collected during classifier training.
    :return: Dispatch outcome dictionary, or None when explainability is disabled for this classifier.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = _runtime.CONFIG  # Preserve existing CONFIG fallback behavior.
    explainability_config = config.get("explainability", {})  # Read explainability settings from configuration.
    if not explainability_config.get("enabled", False):  # Preserve disabled-run behavior.
        return None  # Return without dispatch when explainability is disabled.
    if experiment_mode != "original_only":  # Preserve original-only explainability behavior.
        return None  # Return without dispatch for augmented experiments.
    hyperparameter_label = (
        "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
    )  # Resolve HP label for isolated output paths.
    explainability_feature_set = (  # Isolate explainability artifacts across default and optimized HP runs.
        f"{feature_set} - {hyperparameter_label}"
    )
    average_training_ram = _runtime.resolve_training_ram_percent(
        training_ram_stats, "average_percent"
    )  # Read average classifier training RAM usage.
    latest_training_ram = _runtime.resolve_training_ram_percent(
        training_ram_stats, "latest_percent"
    )  # Read latest classifier training RAM usage.
    dispatch_ram = (
        _runtime.read_system_ram_percent()
    )  # Read current system RAM usage at the exact explainability dispatch point.
    threshold = _runtime.EXPLAINABILITY_RAM_THRESHOLD_PERCENT  # Resolve strict asynchronous RAM threshold.
    can_dispatch_async = (
        # Indexed windows borrow the live partition. Never pickle or detach
        # its backing matrix, even if a separate process appears affordable.
        not isinstance(X_test, SequenceWindows)
        and average_training_ram is not None
        and average_training_ram < threshold
        and dispatch_ram < threshold
    )  # Apply strict RAM criteria for asynchronous explainability.
    if can_dispatch_async:  # Attempt process-isolated explainability only when RAM criteria are satisfied.
        _runtime.reap_finished_explainability_processes(
            config=config
        )  # Reap any completed child before considering new dispatch.
        if _runtime.EXPLAINABILITY_PROCESSES:  # Enforce one active asynchronous explainability process at a time.
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}[DEBUG] Waiting for active asynchronous explainability before"
                f" dispatching {model_name}: active={len(_runtime.EXPLAINABILITY_PROCESSES)}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log bounded concurrency synchronization.
            _runtime.finalize_pending_explainability_jobs(
                config=config, terminate=False
            )  # Wait for existing child before starting another child.
        try:  # Start process-isolated explainability and fall back to synchronous on unsafe startup.
            process_record = _runtime.start_explainability_process(
                model,
                model_name,
                X_test,
                y_test,
                feature_names,
                dataset_file,
                explainability_feature_set,
                execution_mode,
                config,
            )  # Start child and wait for startup confirmation.
            _runtime.EXPLAINABILITY_PROCESSES.append(process_record)  # Track child for later finalization.
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}[DEBUG] Explainability dispatch: model={model_name},"
                f" feature_set={explainability_feature_set},"
                f" avg_training_ram={_runtime.format_ram_percent(average_training_ram)},"
                f" latest_training_ram={_runtime.format_ram_percent(latest_training_ram)},"
                f" dispatch_ram={_runtime.format_ram_percent(dispatch_ram)}, mode=asynchronous,"
                f" pid={process_record['process'].pid}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Log asynchronous dispatch decision.
            return {
                "mode": "asynchronous",
                "pid": process_record["process"].pid,
                "average_training_ram": average_training_ram,
                "latest_training_ram": latest_training_ram,
                "dispatch_ram": dispatch_ram,
            }  # Return asynchronous dispatch metadata.
        except Exception as e:  # Fall back to synchronous explainability when process startup is unsafe.
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Asynchronous explainability could not start for"
                f" {model_name} - {explainability_feature_set}: {e}. Falling back to synchronous"
                f" execution.{_runtime.Style.RESET_ALL}"
            )  # Log fallback reason using existing warning style.
            _runtime.send_exception_via_telegram(
                type(e), e, e.__traceback__
            )  # Report unsafe asynchronous startup through existing exception notification.
    else:  # Use synchronous explainability when RAM criteria are not satisfied.
        reason = (
            "training_average_unavailable" if average_training_ram is None else "ram_threshold_not_met"
        )  # Resolve synchronous dispatch reason.
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}[DEBUG] Explainability dispatch: model={model_name},"
            f" feature_set={explainability_feature_set},"
            f" avg_training_ram={_runtime.format_ram_percent(average_training_ram)},"
            f" latest_training_ram={_runtime.format_ram_percent(latest_training_ram)},"
            f" dispatch_ram={_runtime.format_ram_percent(dispatch_ram)},"
            f" threshold={_runtime.format_ram_percent(threshold)}, mode=synchronous,"
            f" reason={reason}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log synchronous dispatch decision.
    _runtime.execute_explainability_job(
        model,
        model_name,
        X_test,
        y_test,
        list(feature_names) if feature_names is not None else [],
        dataset_file,
        explainability_feature_set,
        execution_mode,
        config,
    )  # Run explainability before the next classifier starts.
    _runtime.gc.collect()  # Reclaim explainability temporaries before returning to the classifier loop.
    _runtime.verbose_output(
        f"{_runtime.BackgroundColors.GREEN}Completed synchronous explainability for"
        f" {_runtime.BackgroundColors.CYAN}{model_name} - {explainability_feature_set}{_runtime.Style.RESET_ALL}",
        config=config,
    )  # Log synchronous explainability completion.
    return {
        "mode": "synchronous",
        "pid": None,
        "average_training_ram": average_training_ram,
        "latest_training_ram": latest_training_ram,
        "dispatch_ram": dispatch_ram,
    }  # Return synchronous dispatch metadata.


def finalize_pending_explainability_jobs(
    config=None,
    terminate=False,
    *,
    _runtime,
):
    """
    Wait for asynchronous explainability processes and surface failures.

    :param config: Configuration dictionary used for logging.
    :param terminate: Whether live children should be terminated during abnormal shutdown.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = _runtime.CONFIG  # Preserve existing CONFIG fallback behavior.
    tracked_processes = list(_runtime.EXPLAINABILITY_PROCESSES)  # Snapshot tracked child processes before waiting.
    if not tracked_processes:  # Skip finalization when no child processes are tracked.
        return  # Return immediately when there is nothing to finalize.
    _runtime.EXPLAINABILITY_PROCESSES.clear()  # Prevent duplicate finalization of the same child records.
    _runtime.verbose_output(
        f"{_runtime.BackgroundColors.GREEN}Waiting for {len(tracked_processes)} asynchronous explainability process(es)"
        f" to finish before shutdown.{_runtime.Style.RESET_ALL}",
        config=config,
    )  # Log explainability finalization.
    finalization_errors: list[Exception] = []  # Collect child finalization errors for propagation.
    for process_record in tracked_processes:  # Finalize every tracked child process.
        try:  # Join one child and validate its final status.
            _runtime.finalize_explainability_process_record(
                process_record, config=config, terminate=terminate
            )  # Reap one child process and report failure status.
        except Exception as e:  # Collect child finalization errors.
            finalization_errors.append(e)  # Preserve child finalization error.
            print(str(e))  # Print finalization error through existing logging path.
            _runtime.send_exception_via_telegram(
                type(e), e, e.__traceback__
            )  # Send finalization failure details through Telegram.
            if terminate:  # Do not mask an earlier abnormal parent failure.
                continue  # Continue cleanup for remaining child processes.
    if finalization_errors and not terminate:  # Surface child failures before successful program completion.
        raise RuntimeError(
            "; ".join(str(error) for error in finalization_errors)
        )  # Raise combined child finalization failure.


def reap_finished_explainability_processes(
    config=None,
    *,
    _runtime,
):
    """
    Reap completed asynchronous explainability processes.

    :param config: Configuration dictionary used for logging.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = _runtime.CONFIG  # Preserve existing CONFIG fallback behavior.
    tracked_processes = list(_runtime.EXPLAINABILITY_PROCESSES)  # Snapshot tracked process records before mutation.
    _runtime.EXPLAINABILITY_PROCESSES.clear()  # Rebuild the active process list after reaping completed records.
    for process_record in tracked_processes:  # Inspect each tracked explainability child.
        process = process_record.get("process")  # Read process object from record.
        if process is not None and process.is_alive():  # Keep live child records for later finalization.
            _runtime.EXPLAINABILITY_PROCESSES.append(process_record)  # Preserve active child process record.
        else:  # Reap completed child process immediately.
            _runtime.finalize_explainability_process_record(
                process_record, config=config, terminate=False
            )  # Join and validate completed child process status.
