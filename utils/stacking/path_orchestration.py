"""Stacking file discovery and execution-mode dispatch.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""

from utils.stacking.run_outcome import batch
from utils.stacking.runtime_recovery import log_pipeline_failure
from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion


def determine_files_to_process(csv_file, input_path, config, *, _runtime):
    """
    Determines which files to process based on CLI override or directory scan.

    :param csv_file: Optional CSV file path from CLI argument
    :param input_path: Directory path to search for CSV files
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of file paths to process
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Determining files to process from path:"
            f" {_runtime.BackgroundColors.CYAN}{input_path}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        if csv_file:  # If a specific CSV file is provided via CLI
            try:  # Attempt to validate CSV file path
                abs_csv = _runtime.os.path.abspath(csv_file)  # Get absolute path of CSV file
                abs_input = _runtime.os.path.abspath(input_path)  # Get absolute path of input directory
                if abs_csv.startswith(abs_input):  # If CSV file belongs to this input path
                    return [csv_file]  # Return list with single CSV file
                else:  # CSV override does not belong to this path
                    return []  # Return empty list to skip this path
            except Exception:  # If validation fails
                _exit_if_coordinator_memory_exhaustion()
                return []  # Return empty list on error
        else:  # No CLI override, scan directory for dataset files
            dataset_format = config.get("stacking", {}).get(
                "dataset_file_format", "csv"
            )  # Read configured dataset file format
            dataset_extension = _runtime.resolve_format_extension(
                dataset_format
            )  # Resolve format string to file extension
            return _runtime.get_files_to_process(
                input_path, file_extension=dataset_extension, config=config
            )  # Get list of dataset files to process
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


@batch
def execute_binary_mode_pipeline(files_to_process, local_dataset_name, config, *, _runtime):
    """
    Execute separate files evaluation classification pipeline only.

    :param files_to_process: List of file paths to process
    :param local_dataset_name: Name of the dataset being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}Execution Mode: SEPARATE FILES"
            f" EVALUATION{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output execution mode

        for file_idx, file in enumerate(
            files_to_process, start=1
        ):  # Iterate each file independently to avoid data leakage between files
            print(
                f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[DEBUG] [SEPARATE_FILES]"
                f" [{file_idx}/{len(files_to_process)}] Evaluating file:"
                f" {_runtime.os.path.basename(file)}{_runtime.Style.RESET_ALL}"
            )  # Log file index and name
            _runtime.send_telegram_message(
                _runtime.TELEGRAM_BOT,
                [
                    f"[SEPARATE_FILES] [{file_idx}/{len(files_to_process)}] Evaluating:"
                    f" {_runtime.os.path.basename(file)}"
                ],
            )  # Notify Telegram about per-file evaluation start
            _runtime.orchestrate_all_combinations(
                file, dataset_name=local_dataset_name, config=config
            )  # Orchestrate all combinations for separate files evaluation mode
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


@batch
def process_files_in_path(input_path, dataset_name, config, *, _runtime):
    """
    Processes all files in a given input path including file discovery and dataset combination.

    :param input_path: Directory path containing files to process
    :param dataset_name: Name of the dataset being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Processing files in path:"
            f" {_runtime.BackgroundColors.CYAN}{input_path}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        if not _runtime.verify_filepath_exists(input_path):  # If the input path does not exist
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.YELLOW}Skipping missing path:"
                f" {_runtime.BackgroundColors.CYAN}{input_path}{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Output skip message
            return  # Exit function early

        csv_file = config.get("execution", {}).get("csv_file", None)  # Get CSV file override from config
        execution_mode = config.get("execution", {}).get(
            "execution_mode", "both"
        )  # Get execution mode from config (separate_files/combined_files/both, default: both)

        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[DEBUG] Classification mode:"
            f" {execution_mode}{_runtime.Style.RESET_ALL}"
        )  # Log the resolved classification mode

        _runtime.write_memory_phase_event(
            "before_combined_file_discovery",
            config=config,
            dataset_source=input_path,
            dataset_identity=dataset_name,
            event_outcome="starting",
        )  # Publish file discovery start
        files_to_process = _runtime.determine_files_to_process(
            csv_file, input_path, config=config
        )  # Determine which files to process
        _runtime.write_memory_phase_event(
            "after_combined_file_discovery",
            config=config,
            dataset_source=input_path,
            dataset_identity=dataset_name,
            source_file_count=len(files_to_process),
            source_files=[_runtime.os.path.basename(str(path)) for path in files_to_process],
            event_outcome="completed",
        )  # Publish file discovery completion
        if not config.get("stacking", {}).get(
            "automl_only", False
        ):  # Leave regular stacking results untouched in isolated AutoML mode.
            _runtime.migrate_experiment_result_files_for_startup(
                input_path, files_to_process, execution_mode, config=config
            )  # Normalize active result storage before any experiment planning.

        local_dataset_name = dataset_name or _runtime.get_dataset_name(
            input_path
        )  # Use provided dataset name or infer from path

        if (
            execution_mode == "both"
        ):  # If BOTH execution modes are enabled (run separate files first, then combined files)
            print(
                f"{_runtime.BackgroundColors.CYAN}[DEBUG] Running separate files and combined files classification"
                f" pipelines sequentially{_runtime.Style.RESET_ALL}"
            )  # Log both mode execution
            _runtime.execute_both_mode_pipeline(
                files_to_process, local_dataset_name, config=config
            )  # Run separate files + combined files pipelines sequentially
        elif execution_mode == "combined_files":  # If combined files evaluation execution mode is enabled
            print(
                f"{_runtime.BackgroundColors.CYAN}[DEBUG] Running combined files evaluation classification"
                f" pipeline{_runtime.Style.RESET_ALL}"
            )  # Log combined files evaluation pipeline start
            _runtime.execute_combined_files_mode_pipeline(
                files_to_process, local_dataset_name, config=config
            )  # Run combined files evaluation pipeline only
        else:  # If separate files evaluation execution mode (default)
            print(
                f"{_runtime.BackgroundColors.CYAN}[DEBUG] Running separate files evaluation classification"
                f" pipeline{_runtime.Style.RESET_ALL}"
            )  # Log separate files evaluation pipeline start
            _runtime.execute_binary_mode_pipeline(
                files_to_process, local_dataset_name, config=config
            )  # Run separate files evaluation pipeline only
    except Exception as e:
        log_pipeline_failure(e)
        _runtime.report_stacking_execution_failure(
            "Path processing failure",
            e,
            {
                "dataset": dataset_name,
                "dataset_path": input_path,
                "execution_mode": execution_mode if "execution_mode" in locals() else None,
            },
        )  # Notify before re-raising path processing failure
        raise


@batch
def process_dataset_paths(dataset_name, paths, config, *, _runtime):
    """
    Processes all paths for a given dataset.

    :param dataset_name: Name of the dataset
    :param paths: List of paths to process for this dataset
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Processing dataset:"
            f" {_runtime.BackgroundColors.CYAN}{dataset_name}{_runtime.Style.RESET_ALL}"
        )  # Print dataset name

        for input_path in paths:  # For each path in the dataset's paths list
            _runtime.process_files_in_path(input_path, dataset_name, config=config)  # Process all files in  this path
    except Exception as e:
        log_pipeline_failure(e)
        _runtime.report_stacking_execution_failure(
            "Dataset path processing failure", e, {"dataset": dataset_name}
        )  # Notify before re-raising dataset processing failure
        raise
