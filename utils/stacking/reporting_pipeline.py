"""Reporting pipeline implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from utils.stacking.run_selection import describe_runs, selected_run_ids


def plot_per_class_metric(
    metric_dict,
    metric_name,
    output_path,
    dpi,
    fmt,
    *,
    _runtime,
):
    """
    Plot a per-class bar chart.

    :param metric_dict: mapping class_label -> {precision, recall, f1}
    :param metric_name: one of 'precision','recall','f1'
    :param output_path: full path to save file
    :param dpi: dpi integer > 0
    :param fmt: file format string
    """

    try:
        labels = sorted(metric_dict.keys(), key=lambda x: str(x))
        values = [float(metric_dict[label].get(metric_name, 0.0)) for label in labels]

        fig, ax = _runtime.plt.subplots(figsize=(max(6, len(labels) * 0.4), 6))
        bars = ax.bar(labels, values, color="tab:blue", alpha=0.8)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel(metric_name.capitalize())
        ax.set_xlabel("Class")
        ax.set_title(f"Stacking - {metric_name.capitalize()} per Class")
        ax.grid(axis="y", alpha=0.25)

        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

        _runtime.plt.tight_layout()
        _runtime.ensure_figure_min_4k_and_save(fig=fig, path=output_path, dpi=dpi, format=fmt, bbox_inches="tight")
        _runtime.plt.close(fig)
    except Exception:
        try:
            _runtime.plt.close()
        except Exception:
            pass
        raise


def plot_global_metrics(
    global_metrics,
    output_path,
    dpi,
    fmt,
    *,
    _runtime,
):
    """
    Plot a deterministic ordered global metrics bar chart.
    Order: Accuracy, Macro F1, Weighted F1, Macro Precision, Macro Recall

    :param global_metrics: dict with keys like 'accuracy', 'macro_f1', etc.
    :param output_path: full path to save file
    :param dpi: dpi integer > 0
    :param fmt: file format string
    :return: None (saves plot to file)
    """

    try:
        order = ["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"]
        labels = ["Accuracy", "Macro F1", "Weighted F1", "Macro Precision", "Macro Recall"]
        values = [float(global_metrics.get(k, 0.0)) for k in order]

        fig, ax = _runtime.plt.subplots(figsize=(8, 6))
        bars = ax.bar(labels, values, color="tab:green", alpha=0.85)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Score")
        ax.set_title("Stacking - Global Metrics")
        ax.grid(axis="y", alpha=0.25)

        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

        _runtime.plt.tight_layout()
        _runtime.ensure_figure_min_4k_and_save(fig=fig, path=output_path, dpi=dpi, format=fmt, bbox_inches="tight")
        _runtime.plt.close(fig)
    except Exception:
        try:
            _runtime.plt.close()
        except Exception:
            pass
        raise


def generate_and_save_metric_plots(
    y_true,
    y_pred,
    stacking_config,
    resolved_results_dir,
    *,
    _runtime,
):
    """
    Orchestrate extraction and saving of all required plots into
    <Feature_Analysis>/<stacking.results_dir>/Plots/

    :param y_true: true labels
    :param y_pred: predicted labels (must be the same predictions used to compute metrics)
    :param stacking_config: config dict for stacking (may contain 'plots')
    :param resolved_results_dir: absolute or project-relative path to stacking results directory
    """

    try:
        plots_cfg = stacking_config.get("plots", {}) if stacking_config is not None else {}
        enabled = plots_cfg.get("enabled", True)
        if not enabled:
            return

        dpi = plots_cfg.get("dpi", 1000)
        fmt = plots_cfg.get("format", "png")
        experiment_run = (
            _runtime.validate_experiment_runs(stacking_config.get("experiment_run", 1), "stacking.experiment_run")
            if stacking_config is not None
            else 1
        )  # Resolve run metadata for plot filenames.

        if not isinstance(dpi, int) or dpi <= 0:
            raise ValueError("plots.dpi must be an integer > 0")
        if fmt not in ("png", "jpg", "pdf", "svg"):
            raise ValueError("plots.format must be one of: png, jpg, pdf, svg")

        plots_dir = _runtime.os.path.join(
            _runtime.os.path.abspath(resolved_results_dir),
            _runtime.config.get("paths", {}).get("plots_subdir", "Plots"),
        )
        print(
            f"{_runtime.BackgroundColors.GREEN}Saving metric plots to:"
            f" {_runtime.BackgroundColors.CYAN}{plots_dir}{_runtime.Style.RESET_ALL}"
        )

        _runtime.validate_output_path(
            _runtime.os.path.abspath(resolved_results_dir), _runtime.os.path.abspath(plots_dir)
        )
        _runtime.os.makedirs(plots_dir, exist_ok=True)

        metrics = _runtime.extract_class_metrics(y_true, y_pred)

        per = metrics.get("per_class", {})

        per_class_f1_path = _runtime.os.path.join(
            plots_dir, f"per_class_f1_Run_{experiment_run}.{fmt}"
        )  # Isolate per-class F1 plot by run.
        per_class_prec_path = _runtime.os.path.join(
            plots_dir, f"per_class_precision_Run_{experiment_run}.{fmt}"
        )  # Isolate per-class precision plot by run.
        per_class_rec_path = _runtime.os.path.join(
            plots_dir, f"per_class_recall_Run_{experiment_run}.{fmt}"
        )  # Isolate per-class recall plot by run.

        _runtime.plot_per_class_metric(per, "f1", per_class_f1_path, dpi, fmt)
        _runtime.plot_per_class_metric(per, "precision", per_class_prec_path, dpi, fmt)
        _runtime.plot_per_class_metric(per, "recall", per_class_rec_path, dpi, fmt)

        global_path = _runtime.os.path.join(
            plots_dir, f"global_metrics_Run_{experiment_run}.{fmt}"
        )  # Isolate global metrics plot by run.
        _runtime.plot_global_metrics(metrics.get("global", {}), global_path, dpi, fmt)

        _runtime.verbose_output(
            f"[STACKING][PLOTS] Saved: {per_class_f1_path}, {per_class_prec_path}, {per_class_rec_path}, {global_path}"
        )
    except Exception as e:
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.YELLOW}Plot generation failed: {e}{_runtime.Style.RESET_ALL}"
        )
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        return


def compute_and_save_tsne_plot(
    X_scaled,
    labels,
    output_path,
    title,
    perplexity=30,
    random_state=42,
    *,
    _runtime,
):
    """
    Compute t-SNE embedding and save visualization plot.

    :param X_scaled: Scaled numeric feature array
    :param labels: Array of labels for coloring
    :param output_path: Full path for saving the plot file
    :param title: Title for the plot
    :param perplexity: t-SNE perplexity parameter
    :param random_state: Random seed for reproducibility
    :return: True if successful, False otherwise
    """

    try:
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Computing t-SNE embedding and saving plot...{_runtime.Style.RESET_ALL}"
        )  # Output verbose message for t-SNE computation

        max_perplexity = (X_scaled.shape[0] - 1) // 3  # Maximum valid perplexity
        actual_perplexity = min(perplexity, max_perplexity)  # Use minimum of requested and maximum

        if actual_perplexity < 5:  # Perplexity too small for meaningful results
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Sample size too small for t-SNE"
                f" (n={X_scaled.shape[0]}).{_runtime.Style.RESET_ALL}"
            )  # Print warning message
            return False  # Return failure flag

        tsne = _runtime.TSNE(
            n_components=2,  # 2D embedding for visualization
            perplexity=actual_perplexity,  # Adjusted perplexity parameter
            random_state=random_state,  # Random seed for reproducibility
            max_iter=1000,  # Number of iterations
        )  # Create t-SNE object

        X_embedded = tsne.fit_transform(X_scaled)  # Compute 2D embedding

        _runtime.plt.figure(figsize=(12, 10))  # Create figure with specified size

        unique_labels = _runtime.np.unique(labels)  # Extract unique label values
        n_labels = len(unique_labels)  # Count unique labels

        cmap = _runtime.plt.cm.get_cmap("rainbow")  # Get rainbow colormap for distinct colors
        colors = cmap(_runtime.np.linspace(0, 1, n_labels))  # Generate distinct colors from colormap

        for idx, label in enumerate(unique_labels):  # Iterate over unique labels
            mask = labels == label  # Create boolean mask for current label
            _runtime.plt.scatter(
                X_embedded[mask, 0],  # X coordinates for current class
                X_embedded[mask, 1],  # Y coordinates for current class
                c=[colors[idx]],  # Color for current class
                label=label,  # Legend label
                alpha=0.6,  # Transparency
                edgecolors='k',  # Black edge color
                linewidth=0.5,  # Edge line width
                s=50,  # Marker size
            )  # Plot scatter points for current class

        _runtime.plt.title(title, fontsize=16, fontweight='bold')  # Set plot title
        _runtime.plt.xlabel('t-SNE Component 1', fontsize=12)  # Set x-axis label
        _runtime.plt.ylabel('t-SNE Component 2', fontsize=12)  # Set y-axis label
        _runtime.plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)  # Add legend outside plot
        _runtime.plt.grid(True, alpha=0.3)  # Add grid with transparency
        _runtime.plt.tight_layout()  # Adjust layout to prevent label cutoff

        _runtime.ensure_figure_min_4k_and_save(
            fig=_runtime.plt.gcf(), path=output_path, dpi=300, bbox_inches='tight'
        )  # Save figure with high resolution
        _runtime.plt.close()  # Close figure to free memory

        print(
            f"{_runtime.BackgroundColors.GREEN}t-SNE plot saved to:"
            f" {_runtime.BackgroundColors.CYAN}{output_path}{_runtime.Style.RESET_ALL}"
        )  # Print success message

        return True  # Return success flag

    except Exception as e:  # t-SNE computation or plotting failed
        print(
            f"{_runtime.BackgroundColors.RED}Error generating t-SNE plot: {e}{_runtime.Style.RESET_ALL}"
        )  # Print error message
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        return False  # Return failure flag


def generate_augmentation_tsne_visualization(
    original_file,
    original_df,
    augmented_df=None,
    augmentation_ratio=None,
    experiment_mode='original_only',
    config=None,
    *,
    _runtime,
):
    """
    Generate t-SNE visualization for data augmentation experiment.

    :param original_file: Path to original dataset file
    :param original_df: DataFrame with original data
    :param augmented_df: DataFrame with augmented data (None for original-only)
    :param augmentation_ratio: Augmentation ratio (e.g., 0.50 for 50%)
    :param experiment_mode: Experiment mode string
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Generating t-SNE visualization for augmentation"
            f" experiment...{_runtime.Style.RESET_ALL}"
        )  # Output verbose message for t-SNE generation

        augmented_file = _runtime.find_data_augmentation_file(original_file)  # Locate augmented data file
        if augmented_file is None:  # No augmented file found
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Cannot generate t-SNE - augmented file path not"
                f" found.{_runtime.Style.RESET_ALL}"
            )  # Print warning message
            return  # Exit function early

        stacking_output_dir = _runtime.get_stacking_output_dir(original_file, config)
        tsne_output_dir = (
            _runtime.Path(stacking_output_dir) / "Plots" / "tsne_plots" / _runtime.Path(original_file).stem
        )
        tsne_output_dir.mkdir(parents=True, exist_ok=True)
        experiment_run = _runtime.get_current_experiment_run(config)  # Resolve run metadata for t-SNE filenames.

        combined_df = _runtime.combine_and_label_augmentation_data(original_df, augmented_df)  # Prepare labeled data

        X_scaled, labels, success = _runtime.prepare_numeric_features_for_tsne(
            combined_df, exclude_col='tsne_label'
        )  # Extract and scale features

        if not success:  # Feature preparation failed
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Skipping t-SNE generation due to feature preparation"
                f" failure.{_runtime.Style.RESET_ALL}"
            )  # Print warning message
            return  # Exit function early

        file_stem = _runtime.Path(original_file).stem  # Extract filename without extension

        if experiment_mode == "original_only":  # Original-only experiment
            plot_filename = (  # Filename for original-only plot
                f"{file_stem}_original_only_tsne_Run_{experiment_run}.png"
            )
            plot_title = f"t-SNE: {file_stem} (Original Only)"  # Title for original-only plot
        else:  # Original versus augmented testing experiment
            ratio_pct = int(augmentation_ratio * 100) if augmentation_ratio else 0  # Convert ratio to percentage
            plot_filename = (  # Filename for augmented plot
                f"{file_stem}_augmented_{ratio_pct}pct_tsne_Run_{experiment_run}.png"
            )
            plot_title = (  # Title for augmented-testing plot
                f"t-SNE: {file_stem} (Original vs {ratio_pct}% Augmented Test)"
            )

        output_path = tsne_output_dir / plot_filename  # Build full output path

        _runtime.compute_and_save_tsne_plot(
            X_scaled, labels, str(output_path), plot_title, random_state=config.get("tsne", {}).get("random_state", 42)
        )  # Generate and save visualization with active run seed

    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def _publish_separate(frame, path, config, runtime, **options):
    """Keep sibling datasets in the shared run CSV while rendering file-specific features separately."""
    from utils import provenance

    if not selected_run_ids(config):
        runtime.generate_csv_and_image(frame, path, is_visualizable=True, index=False, **options)
        if provenance.enabled():
            provenance.record_output(path)
        return
    from tempfile import TemporaryDirectory

    target = runtime.Path(path)
    with runtime.cache_file_lock(str(target), exclusive=True):
        if target.exists():
            previous = runtime.pd.read_csv(target, dtype=str, keep_default_na=False)
            run = str(runtime.get_current_experiment_run(config))
            if not previous["experiment_run"].eq(run).all():
                raise ValueError(f"Inconsistent experiment run in {target}")
            siblings = previous.loc[~previous["dataset"].isin(frame["dataset"])]
            if not siblings.empty:
                frame = runtime.pd.concat([siblings, frame], ignore_index=True)
        frame = frame.sort_values("dataset", kind="stable")
        with TemporaryDirectory(dir=target.parent) as directory:
            staged = runtime.Path(directory) / target.name
            runtime.generate_csv_and_image(frame, staged, is_visualizable=True, index=False, **options)
            staged.replace(target)
            if provenance.enabled():
                provenance.record_output(target)
            image = staged.with_suffix(".png")
            if image.exists():
                image.replace(target.with_suffix(".png"))


def save_augmentation_comparison_results(
    file_path,
    comparison_results,
    config=None,
    *,
    _runtime,
):
    """
    Save data augmentation comparison results to CSV file.

    :param file_path: Path to the original CSV file being processed
    :param comparison_results: List of dictionaries containing comparison metrics
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        augmentation_comparison_filename = config.get("stacking", {}).get(
            "augmentation_comparison_filename", "Data_Augmentation_Comparison_Results.csv"
        )  # Get filename from config
        augmentation_comparison_filename = _runtime.build_experiment_run_filename(
            augmentation_comparison_filename, _runtime.get_current_experiment_run(config)
        )  # Add the active run suffix to comparison output.

        if not comparison_results:  # If no results to save
            return  # Exit early

        file_path_obj = _runtime.Path(file_path)  # Create Path object
        feature_analysis_dir = file_path_obj.parent / "Feature_Analysis"  # Feature_Analysis directory
        _runtime.os.makedirs(feature_analysis_dir, exist_ok=True)  # Ensure directory exists
        output_path = feature_analysis_dir / augmentation_comparison_filename  # Output file path

        df = _runtime.pd.DataFrame(comparison_results)  # Convert results to DataFrame

        column_order = [
            "dataset",
            "feature_set",
            "hyperparameter_mode",
            "classifier_type",
            "model_name",
            "data_source",
            "experiment_id",
            "experiment_run",  # Repeated run index
            "experiment_mode",
            "augmentation_ratio",
            "n_features",
            "n_samples_train",
            "n_samples_test",
            "accuracy",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1_score",
            "macro_f1_score",
            "per_class_f1_scores",
            "fpr",
            "fnr",
            "training_time",
            "accuracy_improvement",
            "weighted_precision_improvement",
            "weighted_recall_improvement",
            "weighted_f1_score_improvement",
            "macro_f1_score_improvement",
            "fpr_improvement",
            "fnr_improvement",
            "training_time_improvement",
            "features_list",
            "Hardware",
        ]  # Define desired column order with experiment traceability columns

        existing_columns = [col for col in column_order if col in df.columns]  # Filter to existing columns
        df = df[existing_columns]  # Reorder DataFrame columns

        df = _runtime.add_hardware_column(df, existing_columns)  # Add hardware specifications column

        _publish_separate(df, output_path, config, _runtime)
        print(
            f"{_runtime.BackgroundColors.GREEN}Saved augmentation comparison results to"
            f" {_runtime.BackgroundColors.CYAN}{output_path}{_runtime.Style.RESET_ALL}"
        )  # Output success message
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def save_stacking_results(
    csv_path,
    results_list,
    config=None,
    *,
    _runtime,
):
    """Save the stacking results to CSV file located in same dataset Feature_Analysis directory.

    Writes richer metadata fields matching RFE outputs: model, dataset, accuracy, precision,
    recall, f1_score, fpr, fnr, elapsed_time_s, cv_method, top_features, rfe_ranking,
    hyperparameters, features_list and Hardware.
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Preparing to save"
            f" {_runtime.BackgroundColors.CYAN}{len(results_list)}{_runtime.BackgroundColors.GREEN} stacking results to"
            f" CSV...{_runtime.Style.RESET_ALL}",
            config=config,
        )

        if not results_list:
            print(f"{_runtime.BackgroundColors.YELLOW}Warning: No results provided to save.{_runtime.Style.RESET_ALL}")
            return

        file_path_obj = _runtime.Path(csv_path)
        output_path = _runtime.get_stacking_results_file_path(
            str(csv_path), config=config
        )  # Resolve the run-specific final result path.
        dataset_root = _runtime.resolve_dataset_root_path(
            str(csv_path)
        )  # Resolve output root from file or directory input.
        feature_analysis_dir = dataset_root / "Feature_Analysis"  # Build Feature_Analysis path from the dataset root.
        _runtime.os.makedirs(feature_analysis_dir, exist_ok=True)

        stacking_results_dir = config.get("stacking", {}).get("results_dir", "Stacking")
        stacking_dir = dataset_root / stacking_results_dir  # Build stacking output path from the dataset root.
        _runtime.os.makedirs(stacking_dir, exist_ok=True)

        run_index = _runtime.get_current_experiment_run(config)  # Resolve the active run for final publication.
        cache_path = _runtime.get_cache_file_path(
            str(csv_path), config=config
        )  # Resolve the run-specific cache path used to guard final publication.
        from utils.stacking.cache_storage import read_cache_pair

        with _runtime.cache_file_lock(
            cache_path, exclusive=True
        ):  # Serialize final export with cache writers for the same run.
            try:
                snapshots, failures = read_cache_pair(cache_path, config, run_index, _runtime.read_validated_cache_file)
                for path, error in failures.values():
                    print(f"[CACHE RECOVERY] Final export is using the valid sibling of {path}: {error}")
                snapshot = snapshots.get("canonical") or snapshots.get("canonical_backup")
                cache_df = snapshot[1] if snapshot else None
                if selected_run_ids(config) and len(snapshots) == 2:
                    backup = snapshots["canonical_backup"][1]
                    if not snapshots["canonical"][1].equals(backup):
                        cache_df, _ = _runtime.merge_valid_cache_snapshots(
                            cache_df, backup, config=config, expected_experiment_run=run_index, source_path=cache_path
                        )
                if cache_df is not None:  # Use recovered cache rows when either source validated.
                    df = cache_df.drop(columns=["cache_schema_version"], errors="ignore")
                else:  # Fall back to the caller-provided completed rows.
                    flat_rows = _runtime.flatten_and_serialize_results(
                        results_list
                    )  # Flatten and serialize all result rows into plain dicts
                    df = _runtime.pd.DataFrame(flat_rows)  # Construct results DataFrame from flattened rows
                if (
                    "top_features" not in df.columns and "features_list" in df.columns
                ):  # Restore duplicate final-export feature column from canonical cache metadata.
                    df["top_features"] = df[
                        "features_list"
                    ]  # Populate final top_features from canonical features_list.
                df = _runtime.reorder_and_annotate_dataframe(
                    df, config=config
                )  # Reorder columns by config order and append hardware annotation
                _runtime.write_memory_phase_event(
                    "final_export",
                    config=config,
                    dataset_source=csv_path,
                    output_path=str(output_path),
                    row_count=len(df),
                    event_outcome="starting",
                )  # Publish final export start
                _publish_separate(df, str(output_path), config, _runtime, encoding="utf-8")
                _runtime.write_memory_phase_event(
                    "final_export",
                    config=config,
                    dataset_source=csv_path,
                    output_path=str(output_path),
                    row_count=len(df),
                    event_outcome="saved",
                )  # Publish final export completion
                print(
                    f"\n{_runtime.BackgroundColors.GREEN}Stacking classifier results successfully saved to"
                    f" {_runtime.BackgroundColors.CYAN}{output_path}{_runtime.Style.RESET_ALL}"
                )  # Notify user of success

                _runtime.export_feature_artifacts(
                    df, file_path_obj, stacking_dir, config=config
                )  # Export feature usage CSV and heatmap to the Stacking directory
            except Exception as e:
                _exit_if_coordinator_memory_exhaustion()
                _runtime.write_memory_phase_event(
                    "final_export",
                    config=config,
                    dataset_source=csv_path,
                    output_path=str(output_path),
                    row_count=len(df) if 'df' in locals() else None,
                    event_outcome=f"failed:{e}",
                )  # Publish final export failure
                if selected_run_ids(config):
                    raise
                print(
                    f"{_runtime.BackgroundColors.RED}Failed to write Stacking Classifier CSV to"
                    f" {_runtime.BackgroundColors.CYAN}{output_path}{_runtime.BackgroundColors.RED}:"
                    f" {e}{_runtime.Style.RESET_ALL}"
                )
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def generate_ratio_comparison_report(
    results_original,
    all_ratio_results,
    config=None,
    *,
    _runtime,
):
    """
    Generates and prints comparison report for ratio-based data augmentation evaluation.
    Compares the original baseline against each augmentation ratio experiment.

    :param results_original: Dictionary of results from original data evaluation
    :param all_ratio_results: Dictionary mapping ratio (float) to results dictionary
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of comparison result entries for CSV export
    """

    try:
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Generating ratio-based data augmentation comparison"
            f" report...{_runtime.Style.RESET_ALL}"
        )  # Output the verbose message

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}{'='*100}{_runtime.Style.RESET_ALL}"
        )  # Print separator line for visual clarity
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}DATA AUGMENTATION RATIO-BASED COMPARISON"
            f" REPORT{_runtime.Style.RESET_ALL}"
        )  # Print report header title
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}{'='*100}{_runtime.Style.RESET_ALL}\n"
        )  # Print closing separator line

        comparison_results = []  # Initialize list for comparison result entries
        no_improvements = {
            "accuracy": 0.0,
            "weighted_precision": 0.0,
            "weighted_recall": 0.0,
            "weighted_f1_score": 0.0,
            "macro_f1_score": 0.0,
            "fpr": 0.0,
            "fnr": 0.0,
            "training_time": 0.0,
        }  # Zero improvements for canonical baseline metrics.

        for key in results_original.keys():  # Iterate through each feature_set/model combination from original results
            orig_result = results_original[key]  # Get the original baseline result entry
            feature_set = orig_result["feature_set"]  # Extract feature set name from result
            model_name = orig_result["model_name"]  # Extract model name from result
            classifier_type = orig_result["classifier_type"]  # Extract classifier type from result
            orig_metrics = _runtime.extract_metrics_from_result(
                orig_result
            )  # Extract metrics list from original result
            orig_experiment_id = orig_result.get("experiment_id", None)  # Get experiment ID from original result

            comparison_results.append(
                _runtime.build_comparison_result_entry(
                    orig_result,
                    feature_set,
                    classifier_type,
                    model_name,
                    "Original",
                    orig_metrics,
                    no_improvements,
                    experiment_id=orig_experiment_id,
                    experiment_mode="original_only",
                    augmentation_ratio=None,
                )
            )  # Add original baseline entry to comparison results

            header_msg = (  # Build header with feature set and model name
                f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Feature Set:"
                f" {_runtime.BackgroundColors.CYAN}{feature_set}{_runtime.BackgroundColors.GREEN} | Model:"
                f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}"
            )
            print(header_msg)  # Print header with feature set and model name
            cfg = config if config is not None else _runtime.CONFIG  # Resolve config or fallback to global CONFIG
            mode_raw = cfg.get("execution", {}).get("execution_mode")  # Obtain execution mode from config if present
            evaluation_mode = (
                mode_raw.replace("_", " ").title().replace(" ", "") if mode_raw else "SeparateFiles"
            )  # Normalize or default
            total_seconds_orig = int(round(orig_metrics[6]))  # Total seconds from original metrics
            human_time_orig = _runtime.calculate_execution_time(
                0, total_seconds_orig
            )  # Human-readable original elapsed time
            msg = (  # Report explicit averaging semantics for baseline metrics.
                f"{_runtime.BackgroundColors.CYAN}{model_name}{_runtime.BackgroundColors.GREEN}: Mode"
                f" {_runtime.BackgroundColors.YELLOW}{evaluation_mode}{_runtime.BackgroundColors.GREEN} | Weighted"
                f" F1-Score {_runtime.BackgroundColors.CYAN}{orig_metrics[3]}{_runtime.BackgroundColors.GREEN} | Macro"
                f" F1-Score: {_runtime.BackgroundColors.CYAN}{orig_metrics[7]}{_runtime.BackgroundColors.GREEN} |"
                f" Accuracy: {_runtime.BackgroundColors.CYAN}{orig_metrics[0]}{_runtime.BackgroundColors.GREEN} |"
                " Weighted Precision:"
                f" {_runtime.BackgroundColors.CYAN}{orig_metrics[1]}{_runtime.BackgroundColors.GREEN} | Weighted"
                f" Recall: {_runtime.BackgroundColors.CYAN}{orig_metrics[2]}{_runtime.BackgroundColors.GREEN} | FPR:"
                f" {_runtime.BackgroundColors.CYAN}{orig_metrics[4]}{_runtime.BackgroundColors.GREEN} | FNR:"
                f" {_runtime.BackgroundColors.CYAN}{orig_metrics[5]}{_runtime.BackgroundColors.GREEN} | Training Time:"
                f" {_runtime.BackgroundColors.CYAN}{int(total_seconds_orig)}s{_runtime.BackgroundColors.GREEN} |"
                " Execution Time:"
                f" {_runtime.BackgroundColors.CYAN}{int(total_seconds_orig)}s{_runtime.BackgroundColors.GREEN} | Total"
                f" Time: {_runtime.BackgroundColors.CYAN}{human_time_orig}"
                f" ({total_seconds_orig}s){_runtime.Style.RESET_ALL}"
            )
            print(msg)  # Print original baseline metrics summary

            for ratio in sorted(all_ratio_results.keys()):  # Iterate over each ratio in sorted order
                ratio_results = all_ratio_results[ratio]  # Get results dict for this ratio
                ratio_result = ratio_results.get(key)  # Get the matching result for this feature_set/model key

                if ratio_result is None:  # If no matching result exists for this ratio
                    continue  # Skip this ratio for this model/feature_set combination

                ratio_metrics = _runtime.extract_metrics_from_result(
                    ratio_result
                )  # Extract metrics list from ratio result
                improvements = _runtime.calculate_all_improvements(
                    orig_metrics, ratio_metrics
                )  # Calculate improvements vs original
                ratio_pct = int(ratio * 100)  # Convert float ratio to integer percentage for display
                ratio_experiment_id = ratio_result.get("experiment_id", None)  # Get experiment ID from ratio result

                comparison_results.append(
                    _runtime.build_comparison_result_entry(
                        orig_result,
                        feature_set,
                        classifier_type,
                        model_name,
                        f"TrainingAugmented@{ratio_pct}%",
                        ratio_metrics,
                        improvements,
                        n_features_override=ratio_result.get("n_features"),
                        n_samples_train_override=ratio_result.get("n_samples_train"),
                        n_samples_test_override=ratio_result.get("n_samples_test"),
                        experiment_id=ratio_experiment_id,
                        experiment_mode="original_training_augmented_training",
                        augmentation_ratio=ratio,
                    )
                )  # Add ratio experiment entry with improvements to comparison results

                f1_improvement = improvements.get(
                    "weighted_f1_score", 0.0
                )  # Extract authoritative weighted F1 improvement for display.
                (
                    _runtime.BackgroundColors.GREEN if f1_improvement >= 0 else _runtime.BackgroundColors.RED
                )  # Choose color based on improvement direction
                total_seconds_ratio = int(round(ratio_metrics[6]))  # Total seconds from ratio experiment metrics
                human_time_ratio = _runtime.calculate_execution_time(
                    0, total_seconds_ratio
                )  # Human-readable ratio elapsed time
                msg = (  # Report explicit averaging semantics for ratio metrics.
                    f"{_runtime.BackgroundColors.CYAN}{model_name}{_runtime.BackgroundColors.GREEN}: Mode"
                    f" {_runtime.BackgroundColors.YELLOW}{evaluation_mode}{_runtime.BackgroundColors.GREEN} | Weighted"
                    f" F1-Score {_runtime.BackgroundColors.CYAN}{ratio_metrics[3]}{_runtime.BackgroundColors.GREEN} |"
                    " Macro F1-Score:"
                    f" {_runtime.BackgroundColors.CYAN}{ratio_metrics[7]}{_runtime.BackgroundColors.GREEN} | Accuracy:"
                    f" {_runtime.BackgroundColors.CYAN}{ratio_metrics[0]}{_runtime.BackgroundColors.GREEN} | Weighted"
                    f" Precision: {_runtime.BackgroundColors.CYAN}{ratio_metrics[1]}{_runtime.BackgroundColors.GREEN} |"
                    " Weighted Recall:"
                    f" {_runtime.BackgroundColors.CYAN}{ratio_metrics[2]}{_runtime.BackgroundColors.GREEN} | FPR:"
                    f" {_runtime.BackgroundColors.CYAN}{ratio_metrics[4]}{_runtime.BackgroundColors.GREEN} | FNR:"
                    f" {_runtime.BackgroundColors.CYAN}{ratio_metrics[5]}{_runtime.BackgroundColors.GREEN} | Training"
                    " Time:"
                    f" {_runtime.BackgroundColors.CYAN}{int(total_seconds_ratio)}s{_runtime.BackgroundColors.GREEN} |"
                    " Execution Time:"
                    f" {_runtime.BackgroundColors.CYAN}{int(total_seconds_ratio)}s{_runtime.BackgroundColors.GREEN} |"
                    f" Total Time: {_runtime.BackgroundColors.CYAN}{human_time_ratio}"
                    f" ({total_seconds_ratio}s){_runtime.Style.RESET_ALL}"
                )
                print(msg)  # Print ratio result metrics with F1 improvement indicator

        return comparison_results  # Return list of all comparison result entries for CSV export
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def print_dataset_evaluation_header(
    data_source_label,
    evaluation_plan,
    execution_mode_str,
    attack_types_combined,
    cached_results=None,
    pending_by_feature=None,
    skip_summary=None,
    *,
    _runtime,
):
    """
    Prints the formatted header block for a dataset evaluation run.

    :param data_source_label: Label identifying the data source being evaluated
    :param evaluation_plan: Ordered runtime combinations represented by the progress bar
    :param execution_mode_str: Execution mode shared by every listed combination
    :param attack_types_combined: Attack types shared by combined-files combinations
    :param cached_results: Optional cached result mapping keyed by global combination ID
    :param pending_by_feature: Optional pending task mapping keyed by feature set
    :param skip_summary: Optional skip-rule summary for this eligible plan.
    :return: None
    """

    try:
        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}{'='*80}{_runtime.Style.RESET_ALL}"
        )  # Print top separator line for evaluation section
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Evaluating on:"
            f" {_runtime.BackgroundColors.CYAN}{data_source_label} Data{_runtime.Style.RESET_ALL}"
        )  # Print the data source label currently being evaluated
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}{'='*80}{_runtime.Style.RESET_ALL}\n"
        )  # Print bottom separator line for evaluation section

        total_combinations = len(evaluation_plan)  # Use the exact ordered plan length displayed by the progress bar
        canonical_total = (
            int(skip_summary.get("canonical_total", total_combinations)) if skip_summary else total_combinations
        )  # Resolve canonical pre-filter total.
        global_ids_by_combination = (
            skip_summary.get("global_ids", {}) if skip_summary else {}
        )  # Resolve stable eligible IDs when skip filtering ran.
        has_pending_duration_metadata = (
            pending_by_feature is not None
        )  # Distinguish cache-classified task queues from legacy count-only headers.
        cached_results = cached_results or {}  # Normalize absent cache classification to an empty recovered block.
        pending_by_feature = (
            pending_by_feature or {}
        )  # Normalize absent pending classification to a fallback pending block.
        pending_global_ids = {
            task["global_id"] for tasks in pending_by_feature.values() for task in tasks
        }  # Preserve actual execution identities from cache partitioning.
        recovered_global_ids = set(cached_results)  # Preserve actual recovered identities from cache partitioning.
        run_values = [
            task.get("experiment_run")
            for tasks in pending_by_feature.values()
            for task in tasks
            if task.get("experiment_run") is not None
        ]  # Collect run metadata from pending tasks.
        run_values.extend(
            result.get("experiment_run")
            for result in cached_results.values()
            if isinstance(result, dict) and result.get("experiment_run") is not None
        )  # Collect run metadata from recovered rows.
        experiment_run = (
            _runtime.parse_persisted_experiment_run_value(run_values[0], "experiment_run") if run_values else 1
        )  # Resolve display run metadata.
        if (
            not pending_global_ids and not recovered_global_ids
        ):  # Preserve legacy callers without precomputed cache classification.
            pending_global_ids = set(
                range(1, total_combinations + 1)
            )  # Treat the whole plan as pending when no cache classification was supplied.

        pending_duration_tasks = [
            task for queue_tasks in pending_by_feature.values() for task in queue_tasks
        ]  # Reuse only cache-filtered pending task descriptors.
        eta_pending_label = (
            _runtime.build_eta_pending_run_experiments_label(pending_duration_tasks)
            if has_pending_duration_metadata
            else "unavailable"
        )  # Share the exact historical ETA semantics used by training progress.
        eta_pending_suffix = (  # Use the requested startup-log delimiter and field name.
            f" - ETA Pending Run Experiments: {eta_pending_label}"
        )
        print(
            f"Evaluation plan: {total_combinations} eligible combinations | Canonical: {canonical_total} | Run:"
            f" {experiment_run} | Recovered eligible: {len(recovered_global_ids)} | Pending eligible:"
            f" {len(pending_global_ids)}\n"
        )  # Print cache-aware full-grid counts.
        print(f"Execution Mode: {execution_mode_str}")  # Print the execution-mode identity shared by the plan
        if attack_types_combined:  # Print the combined attack scope when it participates in cache identity
            print(
                f"Attack Types: {', '.join(str(attack_type) for attack_type in attack_types_combined)}"
            )  # Print the ordered attack-type scope once for the full plan
        print()  # Separate shared identity fields from ordered combinations

        for combination_index, (feature_set, hyperparameters_enabled, augmentation_ratio, classifier) in enumerate(
            evaluation_plan, start=1
        ):  # Print combinations in their exact execution order
            stable_global_id = int(
                global_ids_by_combination.get(
                    (feature_set, hyperparameters_enabled, augmentation_ratio, classifier), combination_index
                )
            )  # Resolve stable global ID for cache reporting.
            if (
                stable_global_id not in recovered_global_ids
            ):  # Print only combinations recovered by cache classification in this block.
                continue  # Move to the next planned combination.
            hyperparameter_label = (
                "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
            )  # Resolve the active hyperparameter label
            augmentation_label = (
                f"{augmentation_ratio * 100:g}%" if augmentation_ratio is not None else "None"
            )  # Resolve train augmentation ratio.
            training_data_label = (
                "Original plus selected synthetic data" if augmentation_ratio is not None else "Original Data"
            )  # Resolve active training source.
            testing_data_label = "Original held-out Data"  # Preserve identical testing source across ratios.
            if stable_global_id == min(
                recovered_global_ids
            ):  # Print the block heading immediately before the first recovered combination.
                print(
                    "Recovered combinations from cache:"
                    f" {len(recovered_global_ids)}/{total_combinations}{eta_pending_suffix}\n"
                )  # Report the same pending-run ETA before cached plan rows.
            print(
                f"[Global ID {stable_global_id}/{canonical_total}] Feature Set: {feature_set} | Classifier:"
                f" {classifier} | Hyperparameters: {hyperparameter_label} | Training Augmentation Ratio:"
                f" {augmentation_label} | Training Data: {training_data_label} | Testing Data: {testing_data_label}"
            )  # Print one complete ordered combination identity.
        if not recovered_global_ids:  # Keep the recovered block visible for empty or absent caches.
            print(
                f"Recovered combinations from cache: 0/{total_combinations}{eta_pending_suffix}"
            )  # Report no cache recoveries with pending-run ETA.
        print()  # Separate recovered and pending plan blocks.

        print(
            f"Pending combinations to execute: {len(pending_global_ids)}/{total_combinations}{eta_pending_suffix}\n"
        )  # Report pending count and historical pending-run ETA.
        feature_sets = list(
            dict.fromkeys(combination[0] for combination in evaluation_plan)
        )  # Preserve first-occurrence feature-set order for the Telegram summary
        hyperparameter_modes = list(
            dict.fromkeys(
                "Optimized Hyperparameters" if combination[1] else "Default Hyperparameters"
                for combination in evaluation_plan
            )
        )  # Preserve first-occurrence runnable hyperparameter order
        augmentation_modes = list(
            dict.fromkeys(
                f"{combination[2] * 100:g}%" if combination[2] is not None else "None"
                for combination in evaluation_plan
            )
        )  # Preserve first-occurrence augmented-test order.
        classifiers = list(
            dict.fromkeys(combination[3] for combination in evaluation_plan)
        )  # Preserve first-occurrence enabled-classifier order
        skip_lines = (
            _runtime.format_skip_rules_for_telegram(skip_summary, len(recovered_global_ids), len(pending_global_ids))
            if skip_summary is not None
            else [
                "Skip rules: Disabled",
                f"Canonical combinations: {canonical_total}",
                "Skipped by rules: 0",
                f"Eligible combinations: {total_combinations}",
                f"Recovered eligible combinations: {len(recovered_global_ids)}",
                f"Pending eligible combinations: {len(pending_global_ids)}",
            ]
        )  # Build explicit Telegram skip fields.

        telegram_summary = "\n".join(
            [
                f"Evaluation plan: {data_source_label} Data",
                f"Experiment run: {experiment_run}",
                f"Eligible total combinations: {total_combinations}",
                f"Recovered eligible from cache: {len(recovered_global_ids)}",
                f"Pending eligible execution: {len(pending_global_ids)}",
                *skip_lines,
                *(skip_summary or {}).get("_cache_reconciliation", []),
                f"Eligible feature sets: {', '.join(feature_sets)}",
                f"Hyperparameters: {', '.join(hyperparameter_modes)}",
                "Training data: Original data plus per-class synthetic rows for active ratios",
                "Testing data: Fixed original held-out partition",
                f"Training augmentation ratios: {', '.join(augmentation_modes)}",
                f"Eligible classifiers: {', '.join(classifiers)}",
                "Detailed ordered plan written to the application log.",
            ]
        )  # Build one condensed Telegram summary from the ordered runtime plan
        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT, telegram_summary
        )  # Send one guarded, length-protected summary for this evaluation section
    except Exception as e:
        print(str(e))
        raise


def print_model_comparison(
    feature_set,
    model_name,
    orig_metrics,
    aug_metrics,
    merged_metrics,
    improvements,
    *,
    _runtime,
):
    """
    Prints detailed comparison of metrics for a single model across data sources.

    :param feature_set: Name of the feature set used
    :param model_name: Name of the model
    :param orig_metrics: List of original data metrics
    :param aug_metrics: List of augmented data metrics
    :param merged_metrics: List of merged data metrics
    :param improvements: Dictionary of improvement percentages
    :return: None
    """

    try:
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Printing comparison for model:"
            f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.BackgroundColors.GREEN}, feature set:"
            f" {_runtime.BackgroundColors.CYAN}{feature_set}{_runtime.Style.RESET_ALL}"
        )  # Output the verbose message

        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Feature Set:"
            f" {_runtime.BackgroundColors.CYAN}{feature_set}{_runtime.BackgroundColors.GREEN} | Model:"
            f" {_runtime.BackgroundColors.CYAN}{model_name}{_runtime.Style.RESET_ALL}"
        )  # Print header with feature set and model name

        acc_label = f"  {_runtime.BackgroundColors.YELLOW}Accuracy:{_runtime.Style.RESET_ALL}"  # Build accuracy label
        print(acc_label)  # Print accuracy label
        acc_values = (  # Build accuracy comparison line using raw floats
            f"    {_runtime.BackgroundColors.GREEN}Original:{_runtime.BackgroundColors.CYAN} {orig_metrics[0]} |"
            f" {_runtime.BackgroundColors.YELLOW}Augmented:{_runtime.BackgroundColors.CYAN} {aug_metrics[0]} |"
            f" {_runtime.BackgroundColors.BOLD}Original+Augmented:{_runtime.BackgroundColors.CYAN} {merged_metrics[0]}"
            f" | {_runtime.BackgroundColors.CYAN}Improvement: {improvements['accuracy']}%{_runtime.Style.RESET_ALL}"
        )
        print(acc_values)  # Print accuracy comparison

        prec_label = (  # Build explicit precision label.
            f"  {_runtime.BackgroundColors.YELLOW}Weighted Precision:{_runtime.Style.RESET_ALL}"
        )
        print(prec_label)  # Print precision label
        prec_values = (  # Build weighted precision comparison.
            f"    {_runtime.BackgroundColors.GREEN}Original:{_runtime.BackgroundColors.CYAN} {orig_metrics[1]} |"
            f" {_runtime.BackgroundColors.YELLOW}Augmented:{_runtime.BackgroundColors.CYAN} {aug_metrics[1]} |"
            f" {_runtime.BackgroundColors.BOLD}Original+Augmented:{_runtime.BackgroundColors.CYAN} {merged_metrics[1]}"
            f" | {_runtime.BackgroundColors.CYAN}Improvement:"
            f" {improvements['weighted_precision']}%{_runtime.Style.RESET_ALL}"
        )
        print(prec_values)  # Print precision comparison

        recall_label = (  # Build explicit recall label.
            f"  {_runtime.BackgroundColors.YELLOW}Weighted Recall:{_runtime.Style.RESET_ALL}"
        )
        print(recall_label)  # Print recall label
        recall_values = (  # Build weighted recall comparison.
            f"    {_runtime.BackgroundColors.GREEN}Original:{_runtime.BackgroundColors.CYAN} {orig_metrics[2]} |"
            f" {_runtime.BackgroundColors.YELLOW}Augmented:{_runtime.BackgroundColors.CYAN} {aug_metrics[2]} |"
            f" {_runtime.BackgroundColors.BOLD}Original+Augmented:{_runtime.BackgroundColors.CYAN} {merged_metrics[2]}"
            f" | {_runtime.BackgroundColors.CYAN}Improvement:"
            f" {improvements['weighted_recall']}%{_runtime.Style.RESET_ALL}"
        )
        print(recall_values)  # Print recall comparison

        f1_label = (  # Build explicit F1 label.
            f"  {_runtime.BackgroundColors.YELLOW}Weighted F1-Score:{_runtime.Style.RESET_ALL}"
        )
        print(f1_label)  # Print F1 score label
        f1_values = (  # Build weighted F1 comparison.
            f"    {_runtime.BackgroundColors.GREEN}Original:{_runtime.BackgroundColors.CYAN} {orig_metrics[3]} |"
            f" {_runtime.BackgroundColors.YELLOW}Augmented:{_runtime.BackgroundColors.CYAN} {aug_metrics[3]} |"
            f" {_runtime.BackgroundColors.BOLD}Original+Augmented:{_runtime.BackgroundColors.CYAN} {merged_metrics[3]}"
            f" | {_runtime.BackgroundColors.CYAN}Improvement:"
            f" {improvements['weighted_f1_score']}%{_runtime.Style.RESET_ALL}"
        )
        print(f1_values)  # Print F1 score comparison

        fpr_label = (  # Build FPR label
            f"  {_runtime.BackgroundColors.YELLOW}FPR (lower is better):{_runtime.Style.RESET_ALL}"
        )
        print(fpr_label)  # Print FPR label
        fpr_values = (  # Build FPR comparison using raw floats
            f"    {_runtime.BackgroundColors.GREEN}Original:{_runtime.BackgroundColors.CYAN} {orig_metrics[4]} |"
            f" {_runtime.BackgroundColors.YELLOW}Augmented:{_runtime.BackgroundColors.CYAN} {aug_metrics[4]} |"
            f" {_runtime.BackgroundColors.BOLD}Original+Augmented:{_runtime.BackgroundColors.CYAN} {merged_metrics[4]}"
            f" | {_runtime.BackgroundColors.CYAN}Change: {improvements['fpr']}%{_runtime.Style.RESET_ALL}"
        )
        print(fpr_values)  # Print FPR comparison

        fnr_label = (  # Build FNR label
            f"  {_runtime.BackgroundColors.YELLOW}FNR (lower is better):{_runtime.Style.RESET_ALL}"
        )
        print(fnr_label)  # Print FNR label
        fnr_values = (  # Build FNR comparison using raw floats
            f"    {_runtime.BackgroundColors.GREEN}Original:{_runtime.BackgroundColors.CYAN} {orig_metrics[5]} |"
            f" {_runtime.BackgroundColors.YELLOW}Augmented:{_runtime.BackgroundColors.CYAN} {aug_metrics[5]} |"
            f" {_runtime.BackgroundColors.BOLD}Original+Augmented:{_runtime.BackgroundColors.CYAN} {merged_metrics[5]}"
            f" | {_runtime.BackgroundColors.CYAN}Change: {improvements['fnr']}%{_runtime.Style.RESET_ALL}"
        )
        print(fnr_values)  # Print FNR comparison

        time_label = (  # Build training time label
            f"  {_runtime.BackgroundColors.YELLOW}Training Time (seconds, lower is better):{_runtime.Style.RESET_ALL}"
        )
        print(time_label)  # Print training time label
        time_values = (  # Build training time comparison line using integer seconds
            f"    {_runtime.BackgroundColors.GREEN}Original:{_runtime.BackgroundColors.CYAN} {int(orig_metrics[6])}s |"
            f" {_runtime.BackgroundColors.YELLOW}Augmented:{_runtime.BackgroundColors.CYAN} {int(aug_metrics[6])}s |"
            f" {_runtime.BackgroundColors.BOLD}Original+Augmented:{_runtime.BackgroundColors.CYAN}"
            f" {int(merged_metrics[6])}s | {_runtime.BackgroundColors.CYAN}Change:"
            f" {improvements['training_time']}%{_runtime.Style.RESET_ALL}\n"
        )
        print(time_values)  # Print training time comparison
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def log_resolved_configuration(
    config,
    *,
    _runtime,
):
    """
    Log the resolved configuration for dataset path and method toggles.

    :param config: Configuration dictionary with resolved settings
    :return: None
    """

    try:
        dataset_path_cli = config.get("execution", {}).get("dataset_path", None)  # Retrieve CLI dataset path override
        methods_cfg = config.get("stacking", {}).get("methods", {})  # Retrieve method toggles from config

        fs_enabled = methods_cfg.get("feature_selection", True)  # Resolve feature selection toggle state
        hp_enabled = methods_cfg.get(
            "hyperparameter_optimization", True
        )  # Resolve hyperparameter optimization toggle state
        da_enabled = methods_cfg.get("augmentation", True)  # Resolve data augmentation toggle state
        automl_enabled = methods_cfg.get("automl", True)  # Resolve AutoML toggle state

        if dataset_path_cli is not None:  # Verify if dataset path was overridden via CLI
            print(
                f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}[INFO] Dataset path override (CLI):"
                f" {_runtime.BackgroundColors.CYAN}{dataset_path_cli}{_runtime.Style.RESET_ALL}"
            )  # Log CLI dataset path override
        else:  # Dataset path is from config.yaml or default
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Dataset path source:"
                f" {_runtime.BackgroundColors.CYAN}config.yaml (default){_runtime.Style.RESET_ALL}"
            )  # Log config-based dataset path
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Execution ID:"
            f" {_runtime.BackgroundColors.CYAN}{_runtime.ensure_execution_id(config)}{_runtime.Style.RESET_ALL}"
        )  # Log the stable top-level execution identity.

        available_classifiers = list(_runtime.classifier_catalog.STACKING_NAMES) + [
            name
            for name in _runtime.classifier_catalog.OPTIONAL_STACKING_NAMES
            if name in (config.get("stacking", {}).get("enabled_classifiers") or [])
        ]  # Mirror the classifier identities and order exposed by the model factory
        configured_classifiers = config.get("stacking", {}).get(
            "enabled_classifiers", None
        )  # Read the optional classifier filter with model-factory fallback semantics
        enabled_classifiers = (
            [
                name
                for name in available_classifiers
                if name not in ("FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM")
            ]
            if configured_classifiers is None
            else [name for name in available_classifiers if name in list(dict.fromkeys(configured_classifiers))]
        )  # Match model-factory defaults while requiring explicit neural selection
        disabled_classifiers = [
            name for name in available_classifiers if name not in enabled_classifiers
        ]  # Resolve classifiers excluded from the model factory
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Enabled classifiers:"
            f" {_runtime.BackgroundColors.CYAN}{', '.join(enabled_classifiers) if enabled_classifiers else 'None'}{
                _runtime.Style.RESET_ALL
            }"
        )  # Log classifiers selected for startup execution
        print(f"{_runtime.BackgroundColors.GREEN}[INFO] Disabled classifiers: {_runtime.BackgroundColors.CYAN}{
                ', '.join(disabled_classifiers) if disabled_classifiers else 'None'
            }{_runtime.Style.RESET_ALL}")  # Log classifiers excluded from startup execution

        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Method toggle — Feature Selection:"
            f" {_runtime.BackgroundColors.CYAN}{fs_enabled}{_runtime.Style.RESET_ALL}"
        )  # Log feature selection toggle state
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Method toggle — Hyperparameter Optimization:"
            f" {_runtime.BackgroundColors.CYAN}{hp_enabled}{_runtime.Style.RESET_ALL}"
        )  # Log hyperparameter optimization toggle state
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Method toggle — Data Augmentation:"
            f" {_runtime.BackgroundColors.CYAN}{da_enabled}{_runtime.Style.RESET_ALL}"
        )  # Log data augmentation toggle state
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Method toggle — AutoML:"
            f" {_runtime.BackgroundColors.CYAN}{automl_enabled}{_runtime.Style.RESET_ALL}"
        )  # Log AutoML toggle state
        print(f"[INFO] Experiment runs: {describe_runs(config)}")
        feature_set_workers = _runtime.validate_feature_set_workers(
            config.get("evaluation", {}).get("feature_set_workers", None)
        )  # Resolve the effective persistent process mapping
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Feature-set workers:"
            f" {_runtime.BackgroundColors.CYAN}{feature_set_workers}{_runtime.BackgroundColors.GREEN} | Start method"
            " when enabled:"
            f" {_runtime.BackgroundColors.CYAN}{_runtime.FEATURE_PROCESS_START_METHOD}{_runtime.Style.RESET_ALL}"
        )  # Log process counts and explicit clean-interpreter start method
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Estimator n_jobs:"
            f" {_runtime.BackgroundColors.CYAN}{config.get('evaluation', {}).get('n_jobs', 1)}{
                _runtime.BackgroundColors.GREEN
            }"
            " | Feature extraction n_jobs:"
            f" {_runtime.BackgroundColors.CYAN}{config.get('evaluation', {}).get('feature_extraction_n_jobs', 1)}{
                _runtime.Style.RESET_ALL
            }"
        )  # Log independent estimator and feature-extraction parallelism
        training_progress_minutes = _runtime.validate_training_progress_interval_minutes(
            config.get("evaluation", {}).get(
                "training_progress_interval_minutes", _runtime.DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES
            )
        )  # Resolve the validated minutes-based progress interval.
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Training progress interval:"
            f" {_runtime.BackgroundColors.CYAN}{training_progress_minutes:g} minutes{_runtime.Style.RESET_ALL}"
        )  # Log the resolved recurring progress interval once.
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Auto-restart on OOM:"
            f" {_runtime.BackgroundColors.CYAN}{bool(config.get('stacking', {}).get('auto_restart_on_oom', True))}{
                _runtime.Style.RESET_ALL
            }"
        )  # Log OOM restart toggle state.
        model_recovery_state = (  # Resolve exact historical recovery state.
            "Enabled" if config.get("stacking", {}).get("model_recovery", False) else "Disabled"
        )
        print(  # Log final historical recovery state controlling execution.
            f"{_runtime.BackgroundColors.GREEN}[INFO] Historical model recovery: "
            f"{_runtime.BackgroundColors.CYAN}{model_recovery_state}{_runtime.Style.RESET_ALL}"
        )
        print(f"[INFO] Completed model retention: {
                (
                    'Keep all'
                    if config.get('stacking', {}).get('keep_trained_models', False)
                    else 'Automatic (retain only for configured consumers or incomplete evidence)'
                )
            }")
        skip_rules = tuple(
            config.get("stacking", {}).get("compiled_skip_combinations", ())
        )  # Read compiled skip rules for display.
        skip_source = config.get("stacking", {}).get(
            "skip_combinations_source", "Default"
        )  # Read resolved skip-rule source.
        for skip_line in _runtime.format_skip_rules_for_info(
            skip_rules, skip_source
        ):  # Emit resolved skip-rule startup INFO lines.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO]"
                f" {_runtime.BackgroundColors.CYAN}{skip_line}{_runtime.Style.RESET_ALL}"
            )  # Log normalized skip-rule configuration.
        only_rules = tuple(
            config.get("stacking", {}).get("compiled_only_combinations", ())
        )  # Read compiled allowlist rules for display.
        only_source = config.get("stacking", {}).get(
            "only_combinations_source", "Default"
        )  # Read resolved allowlist source.
        for only_line in _runtime.format_only_rules_for_info(
            only_rules, only_source
        ):  # Emit resolved allowlist startup INFO lines.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO]"
                f" {_runtime.BackgroundColors.CYAN}{only_line}{_runtime.Style.RESET_ALL}"
            )  # Log normalized only-rule configuration.

        feature_sets_cfg = config.get("stacking", {}).get(
            "feature_sets_config", {}
        )  # Get resolved feature sets configuration
        full_features_flag = feature_sets_cfg.get(
            "use_full", True
        )  # Resolve Full Features flag from feature sets config
        pca_flag = feature_sets_cfg.get("use_pca", True)  # Resolve PCA Components flag from feature sets config
        rfe_flag = feature_sets_cfg.get("use_rfe", True)  # Resolve RFE Features flag from feature sets config
        ga_flag = feature_sets_cfg.get("use_ga", True)  # Resolve GA Features flag from feature sets config
        extra_trees_flag = feature_sets_cfg.get(
            "use_extra_trees", True
        )  # Resolve Extra Trees Features flag from feature sets config
        explicit_features = feature_sets_cfg.get(
            "explicit_features", []
        )  # Retrieve explicit features list from feature sets config

        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Feature set — Full Features:"
            f" {_runtime.BackgroundColors.CYAN}{full_features_flag}{_runtime.Style.RESET_ALL}"
        )  # Log Full Features state
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Feature set — PCA Components:"
            f" {_runtime.BackgroundColors.CYAN}{pca_flag}{_runtime.Style.RESET_ALL}"
        )  # Log PCA Components state
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Feature set — RFE Features:"
            f" {_runtime.BackgroundColors.CYAN}{rfe_flag}{_runtime.Style.RESET_ALL}"
        )  # Log RFE Features state
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Feature set — GA Features:"
            f" {_runtime.BackgroundColors.CYAN}{ga_flag}{_runtime.Style.RESET_ALL}"
        )  # Log GA Features state
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Feature set — Extra Trees Features:"
            f" {_runtime.BackgroundColors.CYAN}{extra_trees_flag}{_runtime.Style.RESET_ALL}"
        )  # Log Extra Trees Features state
        if explicit_features:  # If explicit features list is non-empty
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Feature set — Explicit Features: Enabled"
                f" ({_runtime.BackgroundColors.CYAN}{len(explicit_features)}"
                f" features{_runtime.BackgroundColors.GREEN}){_runtime.Style.RESET_ALL}"
            )  # Log explicit features enabled with count
        else:  # If explicit features list is empty or not provided
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] Feature set — Explicit Features:"
                f" Disabled{_runtime.Style.RESET_ALL}"
            )  # Log explicit features disabled

        overrides = []  # Initialize list for override source tracking

        if dataset_path_cli is not None:  # Verify if dataset path came from CLI
            overrides.append("dataset_path")  # Track dataset path as CLI override

        if any(
            k in methods_cfg for k in ("feature_selection", "hyperparameter_optimization", "augmentation", "automl")
        ):  # Verify if any method toggle was explicitly set
            overrides.append("method_toggles")  # Track method toggles as override source

        if overrides:  # Verify if any overrides were detected
            print(
                f"{_runtime.BackgroundColors.YELLOW}[INFO] Configuration overrides active for:"
                f" {_runtime.BackgroundColors.CYAN}{', '.join(overrides)}{_runtime.Style.RESET_ALL}"
            )  # Log active override sources
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics
