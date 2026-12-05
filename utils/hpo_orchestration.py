"""HPO dataset and representation search orchestration.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""

from typing import Any
import os

from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV
from utils.run_metadata import current_hardware


def process_single_csv_file(csv_path, dir_results_list, cfg_dataset_name, cfg_dataset_path, *, _runtime):
    """Resolve all requested representations before searching any model for this CSV."""
    dataset = _runtime.prepare_dataset(
        csv_path,
        _runtime.HYPERPARAMETER_OPTIMIZATION_SAMPLE_FRACTION,
        _runtime.LOW_MEMORY,
        include_sequence_metadata="LSTM" in _runtime.ENABLED_MODELS,
    )
    representations = [
        _runtime.resolve_representation(dataset, strategy, _runtime.HPO_EXPLICIT_FEATURES, _runtime.HPO_ARTIFACT_PATHS)
        for strategy in _runtime.HPO_FEATURE_SETS
    ]
    models = _runtime.get_models_and_param_grids()
    unknown = set(_runtime.ENABLED_MODELS) - set(models)
    if unknown:
        raise ValueError(f"Unknown or unavailable classifiers: {sorted(unknown)}")
    parent = _runtime.Path(csv_path).resolve().parent
    # The configured path is authoritative. Legacy Classifiers_Hyperparameters is untouched.
    results_path = parent / _runtime.HPO_RESULTS_DIR / _runtime.RESULTS_FILENAME
    cache_root = results_path.parent / (_runtime.CACHE_PREFIX + "HPO_v1")
    export_root = parent / _runtime.MODEL_EXPORT_BASE / "HPO_v1"
    plans = {}
    for name, (model, grid) in models.items():
        keys, combinations, _ = _runtime.expand_parameter_grid(grid)
        plans[name] = [
            dict(zip(keys, combo))
            for combo in combinations
            if _runtime.is_valid_combination(name, dict(zip(keys, combo)))
        ]
    total = sum(map(len, plans.values())) * len(representations)
    print(
        f"HPO preflight: {csv_path} | scope=separate_files | strategies={_runtime.HPO_FEATURE_SETS} | "
        f"classifiers={len(models)} | trials={total} | folds=10 | results={results_path}"
    )
    for representation in representations:
        print(
            f"  {representation.strategy}: {len(representation.outputs)} features;"
            f" provenance={representation.provenance}"
        )
    hardware_label = current_hardware(_runtime.get_hardware_specifications)
    settings = _runtime.TelegramSettings.from_config(_runtime.HPO_RUNTIME_CONFIG)
    for representation in representations:
        started = _runtime.time.monotonic()
        _runtime.notify_hpo(
            f"HPO | {cfg_dataset_name} | {_runtime.Path(csv_path).name} | {representation.strategy} | "
            f"{len(models)} classifiers | {len(representation.outputs)} features"
        )
        for model_index, (name, (model, _)) in enumerate(models.items(), 1):
            context = (
                f"{cfg_dataset_name} | {_runtime.Path(csv_path).name} | {representation.strategy} | "
                f"{name} ({model_index}/{len(models)})"
            )
            observer = _runtime.SearchNotifier(_runtime.notify_hpo, context, settings.progress_pct)
            model_started = _runtime.time.monotonic()
            row = _runtime.run_search(
                dataset,
                representation,
                name,
                model,
                plans[name],
                _runtime.compute_metrics_from_predictions,
                cache_root,
                export_root,
                results_path,
                cfg_dataset_name,
                linear_substitution=_runtime.USE_LINEAR_SVC_FOR_LINEAR_KERNEL and name == "SVM",
                svm_max_iter=_runtime.SVM_MAX_ITER,
                n_jobs=_runtime.N_JOBS,
                parallel_trials=_runtime.ENABLE_PARALLEL_FOR_NON_N_JOBS_CLASSIFIERS
                and name in _runtime.NON_N_JOBS_CLASSIFIERS
                and not type(model).__module__.startswith("thundersvm"),
                skip_existing=(
                    _runtime.SKIP_TRAIN_IF_MODEL_EXISTS or int(os.environ.get(AUTO_RESTART_ATTEMPT_ENV, "0")) > 0
                ),
                hardware=hardware_label,
                performance_config=_runtime.HPO_RUNTIME_CONFIG,
                metric_uses_config=True,
                progress_callback=observer if _runtime.TELEGRAM_BOT is not None else None,
            )
            dir_results_list.append(row)
            _runtime.notify_hpo(
                f"HPO complete | {context} | CV F1={row['best_cv_f1_score']:.6f} | "
                f"Results saved | Trials: {row['n_trials']} | Elapsed: {_runtime.time.monotonic() - model_started:.0f}s"
            )
        print(f"HPO {representation.strategy} completed in {_runtime.time.monotonic() - started:.1f}s")


def run_optimization(*, _runtime):
    """
    Run the optimization loop. Separated from CLI/config parsing so `main()`
    handles configuration and `run_optimization()` performs the processing.
    """
    try:

        print(
            f"{_runtime.BackgroundColors.CLEAR_TERMINAL}{_runtime.BackgroundColors.BOLD}{
                _runtime.BackgroundColors.GREEN
            }Welcome"
            f" to the {_runtime.BackgroundColors.CYAN}Classifiers Hyperparameters"
            f" Optimization{_runtime.BackgroundColors.GREEN} program!{_runtime.Style.RESET_ALL}",
            end="\n",
        )  # Output the welcome message
        start_time = _runtime.datetime.datetime.now()  # Get the start time of the program

        _runtime.notify_hpo(
            f"Starting Classifiers Hyperparameters Optimization at {start_time:%Y-%m-%d %H:%M:%S} | "
            f"Process: {_runtime.CURRENT_RUNTIME_PROCESS_NAME} | Features: {', '.join(_runtime.HPO_FEATURE_SETS)} | "
            f"Classifiers: {len(_runtime.ENABLED_MODELS)}"
        )

        processed_files = 0
        for dataset_name, dirpath in _runtime.iterate_dataset_directories():  # Iterate valid dataset directories
            _runtime.notify_hpo(f"Processing dataset: {dataset_name}")

            csv_files = _runtime.get_files_to_process(
                dirpath, file_extension=".csv"
            )  # Discover CSV files in this directory (non-recursive)
            if not csv_files:  # If no CSV files were discovered in this dirpath
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.YELLOW}No CSV files found in:"
                    f" {_runtime.BackgroundColors.CYAN}{dirpath}{_runtime.Style.RESET_ALL}"
                )  # Verbose notice
                continue  # Move to the next dirpath

            dir_results_list: list[Any] = []  # Aggregate results for all CSVs in this dirpath

            for csv_path in csv_files:  # Process each CSV file found in the current dirpath
                _runtime.notify_hpo(f"Processing CSV file: {_runtime.os.path.basename(csv_path)}")
                _runtime.process_single_csv_file(
                    csv_path, dir_results_list, cfg_dataset_name=dataset_name, cfg_dataset_path=dirpath
                )
                processed_files += 1

        if not processed_files:
            raise ValueError("No input CSV files matched the configured datasets")
        finish_time = _runtime.datetime.datetime.now()  # Get the finish time of the program
        print(
            f"{_runtime.BackgroundColors.GREEN}Start time:"
            f" {_runtime.BackgroundColors.CYAN}{start_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{
                _runtime.BackgroundColors.GREEN
            }Finish"
            " time:"
            f" {_runtime.BackgroundColors.CYAN}{finish_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{
                _runtime.BackgroundColors.GREEN
            }Execution"
            " time:"
            f" {_runtime.BackgroundColors.CYAN}{_runtime.calculate_execution_time(start_time, finish_time)}{
                _runtime.Style.RESET_ALL
            }"
        )  # Output the start and finish times

        _runtime.notify_hpo(
            f"Finished Classifiers Hyperparameters Optimization | Files: {processed_files} | "
            f"Start: {start_time:%Y-%m-%d %H:%M:%S} | Finish: {finish_time:%Y-%m-%d %H:%M:%S} | "
            f"Execution time: {_runtime.calculate_execution_time(start_time, finish_time)}"
        )

        (
            _runtime.atexit.register(_runtime.play_sound) if _runtime.RUN_FUNCTIONS["Play Sound"] else None
        )  # Register the play_sound function to be called when the program finishes
    except Exception as e:
        print(str(e))  # Print exception message to terminal for logs
        _runtime.log_hpo_exception(type(e), e, e.__traceback__)  # Preserve local diagnostics
        raise  # Propagate exception to preserve exit semantics
    finally:
        try:  # Guarantee final completion message always executes regardless of exceptions
            print(
                f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Program"
                f" Finished.{_runtime.Style.RESET_ALL}"
            )  # Output program completion message as final safety guarantee
        except Exception:
            pass  # Ignore any output error during completion message
