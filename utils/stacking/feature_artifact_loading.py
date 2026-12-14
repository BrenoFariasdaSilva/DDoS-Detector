"""Feature artifact loading implementation for stacking.

The structural runtime interface lists only the collaborators used by this
domain. The entry point remains their owner; lookups stay live so callbacks,
mutable process state, and tests retain their existing semantics.
"""

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from utils.stacking.run_artifacts import read_artifact
from typing import Any, Protocol

from utils.feature_payloads import decode_feature_payload


class FeatureArtifactLoadingRuntime(Protocol):
    """Structural contract for live domain collaborators."""

    Any: Any
    BackgroundColors: Any
    CONFIG: Any
    Path: Any
    Style: Any
    ast: Any
    cast: Any
    extract_extra_trees_features: Callable[..., Any]
    extract_genetic_algorithm_features: Callable[..., Any]
    extract_principal_component_analysis_features: Callable[..., Any]
    extract_recursive_feature_elimination_features: Callable[..., Any]
    find_dataset_level_feature_file: Callable[..., Any]
    find_feature_file: Callable[..., Any]
    find_local_feature_file: Callable[..., Any]
    find_parent_feature_file: Callable[..., Any]
    glob: Any
    json: Any
    np: Any
    os: Any
    pd: Any
    record_feature_selection_runtime: Callable[..., Any]
    sanitize_feature_name: Callable[..., Any]
    selected_row_runtime_seconds: Callable[..., Any]
    send_exception_via_telegram: Any
    verbose_output: Callable[..., Any]
    verify_filepath_exists: Callable[..., Any]


def find_local_feature_file(
    file_dir,
    filename,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Attempt to locate <file_dir>/Feature_Analysis/<filename>.

    :param file_dir: Directory to search within
    :param filename: Filename to search for
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: The matching path or None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Verifying local Feature_Analysis/ in directory:"
            f" {_runtime.BackgroundColors.CYAN}{file_dir}{_runtime.BackgroundColors.GREEN} for file:"
            f" {_runtime.BackgroundColors.CYAN}{filename}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        candidate = _runtime.os.path.join(file_dir, "Feature_Analysis", filename)  # Construct candidate path

        if _runtime.verify_filepath_exists(candidate):  # If the candidate file exists
            return candidate  # Return the candidate path

        return None  # Not found
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def find_parent_feature_file(
    file_dir,
    filename,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Ascend parent directories searching for <parent>/Feature_Analysis/<filename>.

    :param file_dir: Directory to search within
    :param filename: Filename to search for
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: The matching path or None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Ascending parent directories from:"
            f" {_runtime.BackgroundColors.CYAN}{file_dir}{_runtime.BackgroundColors.GREEN} searching for file:"
            f" {_runtime.BackgroundColors.CYAN}{filename}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        path = file_dir  # Start from the file's directory
        while True:  # Loop until break
            candidate = _runtime.os.path.join(path, "Feature_Analysis", filename)  # Construct candidate path
            if _runtime.verify_filepath_exists(candidate):  # If the candidate file exists
                return candidate  # Return the candidate path

            parent = _runtime.os.path.dirname(path)  # Get the parent directory
            if parent == path:  # If reached the root directory
                break  # Break the loop

            path = parent  # Move up to the parent directory

        return None  # Not found
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def find_dataset_level_feature_file(
    file_path,
    filename,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Try dataset-level search:

    - /.../Datasets/<dataset_name>/Feature_Analysis/<filename>
    - recursive search under dataset directory

    :param file_path: Path to the file
    :param filename: Filename to search for
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: The matching path or None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Searching dataset-level Feature_Analysis for file:"
            f" {_runtime.BackgroundColors.CYAN}{filename}{_runtime.BackgroundColors.GREEN} related to file:"
            f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        abs_path = _runtime.os.path.abspath(file_path)  # Get absolute path of the input file
        parts = abs_path.split(_runtime.os.sep)  # Split the path into parts

        if "Datasets" not in parts:  # If "Datasets" is not in the path parts
            return None  # Nothing to do

        idx = parts.index("Datasets")  # Get the index of "Datasets"
        if idx + 1 >= len(parts):  # If there is no dataset name after "Datasets"
            return None  # Nothing to do

        dataset_dir = _runtime.os.sep.join(parts[: idx + 2])  # Construct the dataset directory path

        candidate = _runtime.os.path.join(
            dataset_dir, "Feature_Analysis", filename
        )  # Construct candidate path for the direct path
        if _runtime.verify_filepath_exists(candidate):  # If the candidate file exists
            return candidate  # Return the candidate path

        matches = _runtime.glob.glob(
            _runtime.os.path.join(dataset_dir, "**", "Feature_Analysis", filename), recursive=True
        )  # Search recursively
        if matches:  # If matches are found
            return matches[0]  # Return the first match

        return None  # Not found
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def find_feature_file(
    file_path,
    filename,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Locate a feature-analysis CSV file related to `file_path`.

    Search order:
    - <file_dir>/Feature_Analysis/<filename>
    - ascend parent directories verifying <parent>/Feature_Analysis/<filename>
    - dataset-level folder under `.../Datasets/<dataset_name>/Feature_Analysis/<filename>`
    - fallback: search under workspace ./Datasets/**/Feature_Analysis/<filename>

    :param file_path: Path to the file
    :param filename: Filename to search for
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: The matching path or None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Searching for feature analysis file:"
            f" {_runtime.BackgroundColors.CYAN}{filename}{_runtime.BackgroundColors.GREEN} related to file:"
            f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        file_dir = _runtime.os.path.dirname(_runtime.os.path.abspath(file_path))  # Get the directory of the input file

        result = _runtime.find_local_feature_file(
            file_dir, filename, config=config
        )  # 1. Local Feature_Analysis in the same directory
        if result is not None:  # If found
            return result  # Return the result

        result = _runtime.find_parent_feature_file(
            file_dir, filename, config=config
        )  # 2. Ascend parents verifying for Feature_Analysis
        if result is not None:  # If found
            return result  # Return the result

        result = _runtime.find_dataset_level_feature_file(
            file_path, filename, config=config
        )  # 3. Dataset-level Feature_Analysis
        if result is not None:  # If found
            return result  # Return the result

        print(
            f"{_runtime.BackgroundColors.YELLOW}Warning: Feature analysis file"
            f" {_runtime.BackgroundColors.CYAN}{filename}{_runtime.BackgroundColors.YELLOW} not found for dataset"
            " containing"
            f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.BackgroundColors.YELLOW}.{_runtime.Style.RESET_ALL}"
        )  # Output the warning message

        return None  # Return None if not found
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_genetic_algorithm_features(
    file_path,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Extracts the features selected by the Genetic Algorithm from the corresponding
    "Genetic_Algorithm_Results.csv" file located in the "Feature_Analysis"
    subdirectory relative to the input file's directory.

    It specifically retrieves the 'best_features' (a JSON string) from the row
    where the 'run_index' is 'best', and returns it as a Python list.

    :param file_path: Full path to the current CSV file being processed (e.g., "./Datasets/.../DrDoS_DNS.csv").
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of features selected by the GA, or None if the file is not found or fails to load/parse.
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Extracting GA features for file:"
            f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        ga_results_path = _runtime.find_feature_file(
            file_path, "Genetic_Algorithm/Genetic_Algorithm_Results.csv", config=config
        )  # Find the GA results file
        if ga_results_path is None:  # If the GA results file does not exist
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: GA results file not found for dataset containing"
                f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.BackgroundColors.YELLOW}. Skipping GA feature"
                f" extraction for this file.{_runtime.Style.RESET_ALL}"
            )
            return None  # Return None if the file does not exist

        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] GA feature file found:"
            f" {_runtime.BackgroundColors.CYAN}{ga_results_path}{_runtime.Style.RESET_ALL}"
        )  # Log the resolved GA results file path

        try:  # Try to load the GA results
            low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config
            df = read_artifact(
                _runtime.pd.read_csv, ga_results_path, low_memory=low_memory
            )  # Load the full GA results schema to support robust fallback selection
            df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names

            if (
                "best_features" not in df.columns
            ):  # Validate required feature payload column presence before row selection
                print(
                    f"{_runtime.BackgroundColors.RED}Error: 'best_features' column not found in GA results file at"
                    f" {_runtime.BackgroundColors.CYAN}{ga_results_path}{_runtime.Style.RESET_ALL}"
                )  # Report schema mismatch when mandatory best_features column is missing
                return None  # Return None when GA results schema cannot provide selected features

            selected_row = None  # Initialize selected row as None before applying selection rules
            selected_source = ""  # Track selected-row strategy for diagnostic logging

            if "run_index" in df.columns:  # Prefer explicit best-run marker when run_index column exists
                run_index_norm = (
                    df["run_index"].fillna("").astype(str).str.strip().str.lower()
                )  # Normalize run_index values for resilient matching
                best_rows = df[run_index_norm == "best"]  # Select rows explicitly marked as best run
                if not best_rows.empty:  # Continue only when at least one explicit best row exists
                    selected_row = best_rows.iloc[0]  # Select the first explicit best row preserving legacy behavior
                    selected_source = "run_index=best"  # Record legacy selection source for diagnostics

            if selected_row is None:  # Apply fallback logic only when explicit best run marker is unavailable
                best_features_norm = (
                    df["best_features"].fillna("").astype(str).str.strip()
                )  # Normalize best_features payload for emptiness filtering
                candidate_rows = df[
                    best_features_norm != ""
                ]  # Keep only rows that contain a non-empty best_features payload

                metric_column = None  # Initialize metric column name used for fallback ranking
                for candidate_metric in [
                    "cv_f1_score",
                    "test_f1_score",
                    "f1_score",
                    "cv_fnr",
                    "test_fnr",
                    "cv_fpr",
                    "test_fpr",
                ]:  # Try known GA metric fields in priority order
                    if (
                        candidate_metric in candidate_rows.columns
                    ):  # Use first metric field present in the candidate rows
                        metric_column = candidate_metric  # Store detected metric field for row ranking
                        break  # Stop scanning once a valid ranking metric is found

                if (
                    metric_column is not None and not candidate_rows.empty
                ):  # Rank fallback candidates when at least one metric column exists
                    ranked_rows = candidate_rows.copy()  # Copy candidate rows before numeric conversion and sorting
                    ranked_rows[metric_column] = _runtime.pd.to_numeric(
                        ranked_rows[metric_column], errors="coerce"
                    )  # Convert ranking metric to numeric values for deterministic ordering
                    ascending_order = metric_column.lower().endswith("fpr") or metric_column.lower().endswith(
                        "fnr"
                    )  # Use ascending order for error-rate metrics and descending for score metrics
                    ranked_rows = _runtime.cast(_runtime.Any, ranked_rows).sort_values(
                        by=metric_column, ascending=ascending_order, na_position="last"
                    )  # Sort rows by the resolved metric with NaN values placed last
                    if not ranked_rows.empty:  # Continue only when ranking produced at least one usable row
                        selected_row = ranked_rows.iloc[0]  # Select the top-ranked fallback row
                        selected_source = (  # Record metric-based fallback source for diagnostics
                            f"fallback_metric={metric_column}"
                        )

                if (
                    selected_row is None and not candidate_rows.empty
                ):  # Fallback to first valid payload row when no ranking metric was available
                    selected_row = candidate_rows.iloc[0]  # Select first non-empty best_features row as final fallback
                    selected_source = (  # Record positional fallback source for diagnostics
                        "fallback_first_non_empty_best_features"
                    )

            if selected_row is None:  # Abort when no row can provide a valid best_features payload
                print(
                    f"{_runtime.BackgroundColors.RED}Error: 'best' run_index not found in GA results file at"
                    f" {_runtime.BackgroundColors.CYAN}{ga_results_path}{_runtime.BackgroundColors.RED}, and no"
                    f" fallback row with non-empty 'best_features' was found.{_runtime.Style.RESET_ALL}"
                )  # Report final selection failure with explicit fallback outcome
                return None  # Return None when no usable GA feature row is available

            ga_runtime_seconds = _runtime.selected_row_runtime_seconds(
                selected_row, ["elapsed_run_time", "feature_extraction_time_s"]
            )  # Resolve GA runtime from the exact selected artifact row.
            if ga_runtime_seconds is None:  # Warn when selected GA row has no trusted timing field.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: GA feature-selection time unavailable in"
                    f" {_runtime.BackgroundColors.CYAN}{ga_results_path}{_runtime.BackgroundColors.YELLOW}; leaving"
                    f" stacking timing empty.{_runtime.Style.RESET_ALL}"
                )  # Report unavailable GA timing without fabricating a value.
            else:  # Persist exact selected-row GA timing for result construction.
                _runtime.record_feature_selection_runtime(
                    config, "GA Features", ga_runtime_seconds
                )  # Store GA timing for this dataset context.

            best_features_raw = selected_row[
                "best_features"
            ]  # Read serialized best_features payload from the selected row
            parsed_features = best_features_raw  # Initialize parsed payload with raw value before decoding
            parsed_features = decode_feature_payload(
                parsed_features,
                permissive=True,
                json_loads=_runtime.json.loads,
                literal_loads=_runtime.ast.literal_eval,
            )

            if isinstance(parsed_features, (tuple, set)):  # Normalize tuple/set payloads into ordered list container
                parsed_features = list(
                    parsed_features
                )  # Convert tuple/set payload into list for downstream compatibility
            elif isinstance(
                parsed_features, _runtime.np.ndarray
            ):  # Normalize numpy array payloads into Python list container
                parsed_features = (
                    parsed_features.tolist()
                )  # Convert numpy payload into list for downstream compatibility
            elif isinstance(parsed_features, str):  # Normalize single feature string payload into one-item list
                parsed_features = [parsed_features]  # Wrap single feature name string into list container

            if not isinstance(parsed_features, list):  # Validate final decoded payload type before returning features
                print(
                    f"{_runtime.BackgroundColors.RED}Error: Invalid GA 'best_features' payload type"
                    f" ({type(parsed_features).__name__}) in"
                    f" {_runtime.BackgroundColors.CYAN}{ga_results_path}{_runtime.Style.RESET_ALL}"
                )  # Report unsupported payload type to preserve explicit diagnostics
                return None  # Return None when decoded payload is not a feature list

            ga_features = [
                str(f) for f in parsed_features
            ]  # Normalize all feature names to strings for downstream consumers

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Successfully extracted"
                f" {_runtime.BackgroundColors.CYAN}{len(ga_features)}{_runtime.BackgroundColors.GREEN} GA features"
                " using"
                f" {_runtime.BackgroundColors.CYAN}{selected_source}{
                    _runtime.BackgroundColors.GREEN
                }.{_runtime.Style.RESET_ALL}",
                config=config,
            )  # Output the verbose message

            return ga_features  # Return the list of GA features
        except Exception as e:  # If there is an error loading or parsing the file
            _exit_if_coordinator_memory_exhaustion()
            print(
                f"{_runtime.BackgroundColors.RED}Error loading/parsing GA features from"
                f" {_runtime.BackgroundColors.CYAN}{ga_results_path}{_runtime.BackgroundColors.RED}:"
                f" {e}{_runtime.Style.RESET_ALL}"
            )
            return None  # Return None if there was an error
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_principal_component_analysis_features(
    file_path,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Extracts the optimal number of Principal Components (n_components)
    from the "PCA_Results.csv" file located in the "Feature_Analysis"
    subdirectory relative to the input file's directory.

    Selection is based on the safest available PCA ranking logic:
      1. Highest test_f1_score
      2. Lowest test_fnr
      3. Lowest test_fpr
      4. Highest explained_variance
      5. Lowest n_components

    If the PCA results file does not contain the full metric set, the
    function falls back to choosing the row with the highest cv_f1_score.

    :param file_path: Full path to the current CSV file being processed (e.g., "./Datasets/.../DrDoS_DNS.csv").
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Integer representing the optimal number of components (n_components), or None if the file is not found or
        fails to load/parse.
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Extracting PCA features for file:"
            f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        pca_results_path = _runtime.find_feature_file(
            file_path, "PCA/PCA_Results.csv", config=config
        )  # Find the PCA results file
        if pca_results_path is None:  # If the PCA results file does not exist
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: PCA results file not found for dataset containing"
                f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.BackgroundColors.YELLOW}. Skipping PCA feature"
                f" extraction for this file.{_runtime.Style.RESET_ALL}"
            )
            return None  # Return None if the file does not exist

        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] PCA_Results.csv found at:"
            f" {_runtime.BackgroundColors.CYAN}{pca_results_path}{_runtime.Style.RESET_ALL}"
        )  # Identify the analysis CSV resolved for component selection.

        try:  # Try to load the PCA results
            low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config
            df = read_artifact(
                _runtime.pd.read_csv, pca_results_path, low_memory=low_memory
            )  # Load the PCA results file
            df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] PCA analysis results loaded from:"
                f" {_runtime.BackgroundColors.CYAN}{pca_results_path}{_runtime.Style.RESET_ALL}"
            )  # Confirm successful CSV parsing before ranking configurations.

            if df.empty:  # Verify if the DataFrame is empty
                print(
                    f"{_runtime.BackgroundColors.RED}Error: PCA results file at"
                    f" {_runtime.BackgroundColors.CYAN}{pca_results_path}{_runtime.BackgroundColors.RED} is"
                    f" empty.{_runtime.Style.RESET_ALL}"
                )
                return None  # Return None if the DataFrame is empty

            required_columns = ["n_components", "cv_f1_score"]  # Required columns for PCA selection
            for col in required_columns:  # Ensure the required columns are present
                if col not in df.columns:
                    raise KeyError(col)  # Raise if a required column is missing

            metric_columns = ["test_f1_score", "test_fnr", "test_fpr", "explained_variance"]  # Metrics for safe ranking
            if all(col in df.columns for col in metric_columns):  # Use the full ranking only if all metrics exist
                df = df.copy()  # Make a copy before numeric conversion
                df["n_components"] = _runtime.pd.to_numeric(
                    df["n_components"], errors="raise"
                )  # Normalize component counts
                df["test_f1_score"] = _runtime.pd.to_numeric(
                    df["test_f1_score"], errors="raise"
                )  # Normalize test F1 scores
                df["test_fnr"] = _runtime.pd.to_numeric(df["test_fnr"], errors="raise")  # Normalize test FNR
                df["test_fpr"] = _runtime.pd.to_numeric(df["test_fpr"], errors="raise")  # Normalize test FPR
                df["explained_variance"] = _runtime.pd.to_numeric(
                    df["explained_variance"], errors="raise"
                )  # Normalize explained variance

                sorted_df = df.sort_values(
                    by=["test_f1_score", "test_fnr", "test_fpr", "explained_variance", "n_components"],
                    ascending=[False, True, True, False, True],
                    kind="mergesort",
                )  # Rank candidates with stable sorting and explicit tie-breakers
                selected_row = sorted_df.iloc[0]  # Select the best row after ranking.
                best_n_components = selected_row["n_components"]  # Select n_components from the best row.
            else:  # Fallback to CV F1 when the full metric set is unavailable
                best_row_index = df["cv_f1_score"].idxmax()  # Find the highest CV F1-Score row
                selected_row = df.loc[best_row_index]  # Select the same CV-ranked PCA row.
                best_n_components = selected_row["n_components"]  # Select n_components from the best CV F1 row

            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Successfully extracted best PCA configuration. Optimal components:"
                f" {_runtime.BackgroundColors.CYAN}{best_n_components}{_runtime.Style.RESET_ALL}"
            )  # Output the verbose message

            best_n_components_int = int(
                _runtime.cast(_runtime.Any, _runtime.pd.to_numeric(best_n_components, errors="raise"))
            )  # Ensure it's an integer
            pca_runtime_seconds = _runtime.selected_row_runtime_seconds(
                selected_row, ["feature_extraction_time_s"]
            )  # Resolve PCA timing from the exact selected component row.
            if pca_runtime_seconds is None:  # Warn when selected PCA row has no trusted timing field.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: PCA feature-selection time unavailable for"
                    f" {_runtime.BackgroundColors.CYAN}{best_n_components_int}{_runtime.BackgroundColors.YELLOW}"
                    " components in"
                    f" {_runtime.BackgroundColors.CYAN}{pca_results_path}{_runtime.BackgroundColors.YELLOW}; leaving"
                    f" stacking timing empty.{_runtime.Style.RESET_ALL}"
                )  # Report unavailable PCA timing without fabricating a value.
            else:  # Persist exact selected-row PCA timing for result construction.
                _runtime.record_feature_selection_runtime(
                    config, "PCA Components", pca_runtime_seconds
                )  # Store PCA timing for this dataset context.
            print(
                f"{_runtime.BackgroundColors.GREEN}[INFO] PCA optimal component count selected from PCA_Results.csv:"
                f" {_runtime.BackgroundColors.CYAN}{best_n_components_int}{_runtime.Style.RESET_ALL}"
            )  # Report the selected component count separately from transformer loading.

            return best_n_components_int  # Return the optimal number of components

        except KeyError as e:  # Handle missing columns
            print(
                f"{_runtime.BackgroundColors.RED}Error: Required column {e} not found in PCA results file at"
                f" {_runtime.BackgroundColors.CYAN}{pca_results_path}{_runtime.Style.RESET_ALL}"
            )
            return None  # Return None if required column is missing
        except Exception as e:  # Handle other errors (loading, parsing, etc.)
            _exit_if_coordinator_memory_exhaustion()
            print(
                f"{_runtime.BackgroundColors.RED}Error loading/parsing PCA features from"
                f" {_runtime.BackgroundColors.CYAN}{pca_results_path}{_runtime.BackgroundColors.RED}:"
                f" {e}{_runtime.Style.RESET_ALL}"
            )
            return None  # Return None if there was an error
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_recursive_feature_elimination_features(
    file_path,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Extracts the "top_features" list (Python literal string) from the first row of the
    "RFE_Run_Results.csv" file located in the "Feature_Analysis" subdirectory
    relative to the input file's directory.

    :param file_path: Full path to the current CSV file being processed (e.g., "./Datasets/.../DrDoS_DNS.csv").
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of top features selected by RFE from the first run, or None if the file is not found or fails to
        load/parse.
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Extracting RFE features for file:"
            f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        rfe_runs_path = _runtime.find_feature_file(
            file_path, "RFE/RFE_Run_Results.csv", config=config
        )  # Find the RFE runs file
        if rfe_runs_path is None:  # If the RFE runs file does not exist
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: RFE runs file not found for dataset containing"
                f" {_runtime.BackgroundColors.CYAN}{file_path}{_runtime.BackgroundColors.YELLOW}. Skipping RFE feature"
                f" extraction for this file.{_runtime.Style.RESET_ALL}"
            )
            return None  # Return None if the file does not exist

        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] RFE feature file found:"
            f" {_runtime.BackgroundColors.CYAN}{rfe_runs_path}{_runtime.Style.RESET_ALL}"
        )  # Log the resolved RFE runs file path

        try:  # Try to load the RFE runs results
            low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config
            df = read_artifact(
                _runtime.pd.read_csv, rfe_runs_path, low_memory=low_memory
            )  # Load full RFE schema so selected-row timing can be preserved when present.
            df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names

            if not df.empty:  # Verify if the DataFrame is not empty
                selected_row = df.loc[0]  # Preserve current first-row RFE feature selection behavior.
                rfe_runtime_seconds = _runtime.selected_row_runtime_seconds(
                    selected_row, ["feature_extraction_time_s"]
                )  # Resolve RFE selector timing only from trusted selector field.
                if (
                    rfe_runtime_seconds is None
                ):  # Warn when selected RFE row has no trusted feature-selection timing field.
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}Warning: RFE feature-selection time unavailable in"
                        f" {_runtime.BackgroundColors.CYAN}{rfe_runs_path}{_runtime.BackgroundColors.YELLOW}; leaving"
                        f" stacking timing empty.{_runtime.Style.RESET_ALL}"
                    )  # Report unavailable RFE timing without fabricating a value.
                else:  # Persist exact selected-row RFE timing for result construction.
                    _runtime.record_feature_selection_runtime(
                        config, "RFE Features", rfe_runtime_seconds
                    )  # Store RFE timing for this dataset context.
                top_features_raw = selected_row["top_features"]  # Get the "top_features" from the selected row

                rfe_features = top_features_raw  # Keep raw value and normalize below to avoid string/char splitting
                rfe_features = decode_feature_payload(
                    rfe_features,
                    permissive=True,
                    json_loads=_runtime.json.loads,
                    literal_loads=_runtime.ast.literal_eval,
                )

                if isinstance(
                    rfe_features, (tuple, set)
                ):  # Normalize tuple/set payloads to list for downstream compatibility
                    rfe_features = list(rfe_features)
                elif isinstance(
                    rfe_features, _runtime.np.ndarray
                ):  # Normalize numpy array payloads to list for downstream compatibility
                    rfe_features = rfe_features.tolist()
                elif isinstance(rfe_features, str):  # Defensive fallback: treat single feature name as one-item list
                    rfe_features = [rfe_features]

                if not isinstance(rfe_features, list):  # Validate normalized payload type before returning
                    raise ValueError(f"Invalid RFE top_features payload type: {type(rfe_features).__name__}")

                rfe_features = [str(f) for f in rfe_features]  # Ensure all feature names are strings

                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.GREEN}Successfully extracted RFE top features from artifact row 1."
                    f" Total features: {_runtime.BackgroundColors.CYAN}{len(rfe_features)}{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Output the verbose message

                return rfe_features  # Return the list of RFE features
            else:  # If the DataFrame is empty
                print(
                    f"{_runtime.BackgroundColors.RED}Error: RFE runs file at"
                    f" {_runtime.BackgroundColors.CYAN}{rfe_runs_path}{_runtime.BackgroundColors.RED} is"
                    f" empty.{_runtime.Style.RESET_ALL}"
                )
                return None  # Return None if the file is empty

        except Exception as e:  # If there is an error loading or parsing the file
            _exit_if_coordinator_memory_exhaustion()
            print(
                f"{_runtime.BackgroundColors.RED}Error loading/parsing RFE features from"
                f" {_runtime.BackgroundColors.CYAN}{rfe_runs_path}{_runtime.BackgroundColors.RED}:"
                f" {e}{_runtime.Style.RESET_ALL}"
            )
            return None  # Return None if there was an error
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_extra_trees_features(
    file_path,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Extract selected Extra Trees features from the ranked results CSV.

    :param file_path: Full path to the current CSV file or dataset directory being processed.
    :param config: Configuration dictionary, using CONFIG when omitted.
    :return: Ranked selected Extra Trees feature names, or None when disabled.
    """

    try:  # Preserve repository error-reporting contract
        if config is None:  # Use global configuration when omitted
            config = _runtime.CONFIG  # Assign global config fallback

        feature_sets_config = config.get("stacking", {}).get("feature_sets_config", {})  # Read feature-set toggles
        if not feature_sets_config.get("use_extra_trees", True):  # Skip extraction when Extra Trees is disabled
            return None  # Return absent feature list for disabled mode

        extra_trees_config = config.get("extra_trees", {})  # Read Extra Trees configuration
        selection_config = extra_trees_config.get("selection", {})  # Read selected-count configuration
        export_config = extra_trees_config.get("export", {})  # Read Extra Trees export configuration
        expected_count = int(selection_config.get("n_features_to_select", 20))  # Resolve expected Extra-Trees-20 count
        if expected_count < 1:  # Reject invalid selected-feature counts before artifact loading
            raise ValueError(
                "extra_trees.selection.n_features_to_select must be greater than or equal to 1"
            )  # Raise selected-count validation error
        results_filename = str(
            export_config.get("results_filename", "Extra_Trees_Results.csv")
        )  # Resolve configured results filename
        extra_trees_results_path = _runtime.find_feature_file(
            file_path, f"Extra_Trees/{results_filename}", config=config
        )  # Resolve Extra Trees feature-ranking CSV

        if extra_trees_results_path is None:  # Fail clearly when enabled but artifact is absent
            raise FileNotFoundError(
                f"Extra Trees results file not found for dataset containing {file_path}"
            )  # Raise explicit missing-artifact error

        low_memory = config.get("execution", {}).get("low_memory", False)  # Read low-memory CSV mode
        df = read_artifact(
            _runtime.pd.read_csv, extra_trees_results_path, low_memory=low_memory
        )  # Load the ranked Extra Trees result file
        df.columns = df.columns.str.strip()  # Normalize result column names

        required_columns = [
            "feature_name",
            "extra_trees_importance",
            "importance_rank",
            "selected",
        ]  # Define required named schema
        missing_columns = [
            column for column in required_columns if column not in df.columns
        ]  # Identify missing schema columns
        if missing_columns:  # Reject malformed results instead of positional fallback
            raise ValueError(
                f"Extra Trees results file missing required columns: {missing_columns}"
            )  # Raise schema error
        if df.empty:  # Reject empty ranked result files
            raise ValueError(f"Extra Trees results file is empty: {extra_trees_results_path}")  # Raise empty-file error

        if df["feature_name"].isna().any():  # Reject missing selected-feature names
            raise ValueError("Extra Trees results contain missing feature_name values")  # Raise feature-name error
        if df["extra_trees_importance"].isna().any():  # Reject missing importance values
            raise ValueError(
                "Extra Trees results contain missing extra_trees_importance values"
            )  # Raise importance error
        if df["importance_rank"].isna().any():  # Reject missing rank values
            raise ValueError("Extra Trees results contain missing importance_rank values")  # Raise rank error
        if df["selected"].isna().any():  # Reject missing selected-state values
            raise ValueError("Extra Trees results contain missing selected values")  # Raise selected-mask error

        df = df.copy()  # Copy ranked rows before normalization
        df["feature_name"] = df["feature_name"].astype(str).str.strip()  # Normalize feature-name strings
        if (df["feature_name"] == "").any():  # Reject empty feature names
            raise ValueError("Extra Trees results contain empty feature_name values")  # Raise empty-name error
        df["extra_trees_importance"] = _runtime.pd.to_numeric(
            df["extra_trees_importance"], errors="raise"
        )  # Normalize importance values
        df["importance_rank"] = _runtime.pd.to_numeric(df["importance_rank"], errors="raise").astype(
            int
        )  # Normalize integer ranks
        selected_text = df["selected"].astype(str).str.strip().str.lower()  # Normalize selected-state strings
        valid_selected_values = {
            "true",
            "false",
            "1",
            "0",
            "yes",
            "no",
            "selected",
            "not selected",
        }  # Define supported selected-state values
        invalid_selected_values = (
            set(selected_text.unique()) - valid_selected_values
        )  # Identify unsupported selected-state values
        if invalid_selected_values:  # Reject ambiguous selected-state encoding
            raise ValueError(
                f"Extra Trees results contain invalid selected values: {sorted(invalid_selected_values)}"
            )  # Raise selected-mask schema error
        df["selected"] = selected_text.isin(
            {"true", "1", "yes", "selected"}
        )  # Convert selected-state values to boolean mask

        if "dataset_path" in df.columns:  # Verify dataset-path ownership when available
            stored_paths = [
                str(value).strip() for value in df["dataset_path"].dropna().unique() if str(value).strip()
            ]  # Collect stored dataset paths
            if stored_paths:  # Apply ownership validation only when metadata exists
                file_resolved = _runtime.Path(file_path).expanduser().resolve()  # Resolve active dataset path
                ownership_valid = False  # Track whether any stored path matches the active dataset scope
                for stored_path in stored_paths:  # Compare every stored dataset path
                    stored_resolved = (
                        _runtime.Path(stored_path).expanduser().resolve()
                    )  # Resolve stored dataset path relative to cwd
                    if stored_resolved == file_resolved or stored_resolved.is_relative_to(
                        file_resolved if file_resolved.is_dir() else file_resolved.parent
                    ):  # Accept same file or file under active directory
                        ownership_valid = True  # Mark metadata ownership as valid
                        break  # Stop after first valid ownership match
                if not ownership_valid:  # Reject results from another dataset scope
                    raise ValueError(
                        f"Extra Trees results belong to {stored_paths}, not {file_path}"
                    )  # Raise ownership mismatch
        elif "dataset" in df.columns:  # Fall back to dataset stem validation when path metadata is absent
            expected_names = {
                _runtime.Path(file_path).stem,
                _runtime.Path(file_path).name,
                _runtime.Path(file_path).parent.name,
            }  # Resolve accepted dataset identity tokens
            dataset_names = {
                str(value).strip() for value in df["dataset"].dropna().unique() if str(value).strip()
            }  # Collect stored dataset identifiers
            if dataset_names and dataset_names.isdisjoint(expected_names):  # Reject mismatched dataset identities
                raise ValueError(
                    f"Extra Trees results dataset values {sorted(dataset_names)} do not match {sorted(expected_names)}"
                )  # Raise ownership mismatch

        selected_rows = df[df["selected"]].sort_values(
            ["importance_rank", "extra_trees_importance"], ascending=[True, False], kind="mergesort"
        )  # Preserve ranked selected-feature order
        actual_count = int(len(selected_rows))  # Count selected rows
        if actual_count != expected_count:  # Enforce exact configured selection size
            raise ValueError(
                f"Extra Trees selected {actual_count} features but expected {expected_count}"
            )  # Raise selection-count mismatch
        if (
            "actual_selected_feature_count" in df.columns
            and int(_runtime.pd.to_numeric(df["actual_selected_feature_count"].dropna().iloc[0], errors="raise"))
            != actual_count
        ):  # Validate recorded actual count when present
            raise ValueError(
                "Extra Trees actual_selected_feature_count does not match selected rows"
            )  # Raise recorded-count mismatch
        if (
            "configured_selected_feature_count" in df.columns
            and int(_runtime.pd.to_numeric(df["configured_selected_feature_count"].dropna().iloc[0], errors="raise"))
            != expected_count
        ):  # Validate recorded configured count when present
            raise ValueError(
                "Extra Trees configured_selected_feature_count does not match configuration"
            )  # Raise configured-count mismatch

        selected_features = selected_rows["feature_name"].tolist()  # Convert selected names to ordered list
        extra_trees_runtime_seconds = _runtime.selected_row_runtime_seconds(
            selected_rows.iloc[0], ["elapsed_run_time", "feature_extraction_time_s"]
        )  # Resolve timing from one selected row without summing duplicated ranked rows.
        if extra_trees_runtime_seconds is None:  # Warn when selected Extra Trees rows have no trusted timing field.
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: Extra Trees feature-selection time unavailable in"
                f" {_runtime.BackgroundColors.CYAN}{extra_trees_results_path}{_runtime.BackgroundColors.YELLOW};"
                f" leaving stacking timing empty.{_runtime.Style.RESET_ALL}"
            )  # Report unavailable Extra Trees timing without fabricating a value.
        else:  # Persist exact selected-row Extra Trees timing for result construction.
            _runtime.record_feature_selection_runtime(
                config, "Extra Trees Features", extra_trees_runtime_seconds
            )  # Store Extra Trees timing for this dataset context.
        if len(selected_features) != len(set(selected_features)):  # Reject duplicate selected features
            raise ValueError("Extra Trees selected features contain duplicates")  # Raise duplicate-feature error
        excluded_names = {
            "unnamed 0",
            "unnamed_0",
            "flow id",
            "flow_id",
            "source ip",
            "source_ip",
            "destination ip",
            "destination_ip",
            "timestamp",
        }  # Define leakage-prone selected-name identities
        blocked_features = [
            feature for feature in selected_features if _runtime.sanitize_feature_name(feature) in excluded_names
        ]  # Identify selected metadata columns
        if blocked_features:  # Reject leakage-prone selected columns
            raise ValueError(
                f"Extra Trees selected excluded metadata columns: {blocked_features}"
            )  # Raise leakage-column error

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Extra Trees Features successfully loaded for"
            f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(str(file_path))}{
                _runtime.BackgroundColors.GREEN
            }."
            f" Total features: {_runtime.BackgroundColors.CYAN}{len(selected_features)}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log successful Extra Trees load
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Extra Trees Selected Features:"
            f" {_runtime.BackgroundColors.CYAN}{selected_features}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Log selected Extra Trees features
        return selected_features  # Return ranked selected names
    except Exception as e:  # Preserve repository exception reporting
        print(str(e))  # Print error to terminal for server logs
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to prevent silent Full Features fallback


def load_feature_selection_results(
    file_path,
    config,
    *,
    _runtime: FeatureArtifactLoadingRuntime,
):
    """
    Load GA, RFE, PCA, and Extra Trees feature selection artifacts for a given dataset file and
    print concise status messages.

    :param file_path: Path to the dataset CSV being processed.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features)
    """
    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG
        config.setdefault("stacking", {})["feature_selection_runtime_s_by_feature_set"] = {
            "full": 0.0
        }  # Reset selected artifact timings for this dataset context.

        ga_selected_features = _runtime.extract_genetic_algorithm_features(
            file_path, config=config
        )  # Extract GA features
        if ga_selected_features:  # If GA features were successfully extracted
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Genetic Algorithm Features successfully loaded for"
                f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(file_path)}{
                    _runtime.BackgroundColors.GREEN
                }."
                " Total features:"
                f" {_runtime.BackgroundColors.CYAN}{len(ga_selected_features)}{_runtime.Style.RESET_ALL}",
                config=config,
            )
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Genetic Algorithm Selected Features - {len(ga_selected_features)}"
                f" features: {_runtime.BackgroundColors.CYAN}{ga_selected_features}{_runtime.Style.RESET_ALL}",
                config=config,
            )
        else:  # If GA features were not extracted
            print(
                f"{_runtime.BackgroundColors.YELLOW}Proceeding without GA features for"
                f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(file_path)}{_runtime.Style.RESET_ALL}"
            )

        pca_n_components = _runtime.extract_principal_component_analysis_features(
            file_path, config=config
        )  # Extract PCA components
        if pca_n_components:  # If PCA components were successfully extracted
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}PCA optimal components successfully loaded for"
                f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(file_path)}{
                    _runtime.BackgroundColors.GREEN
                }:"
                f" {_runtime.BackgroundColors.CYAN}{pca_n_components}{_runtime.Style.RESET_ALL}",
                config=config,
            )
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}PCA Number of Components - {pca_n_components} components:"
                f" {_runtime.BackgroundColors.CYAN}{pca_n_components}{_runtime.Style.RESET_ALL}",
                config=config,
            )
        else:  # If PCA components were not extracted
            print(
                f"{_runtime.BackgroundColors.YELLOW}Proceeding without PCA components for"
                f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(file_path)}{_runtime.Style.RESET_ALL}"
            )

        rfe_selected_features = _runtime.extract_recursive_feature_elimination_features(
            file_path, config=config
        )  # Extract RFE features
        if rfe_selected_features:  # If RFE features were successfully extracted
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}RFE Features successfully loaded for"
                f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(file_path)}{
                    _runtime.BackgroundColors.GREEN
                }."
                " Total features:"
                f" {_runtime.BackgroundColors.CYAN}{len(rfe_selected_features)}{_runtime.Style.RESET_ALL}",
                config=config,
            )
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}RFE Selected Features - {len(rfe_selected_features)} features:"
                f" {_runtime.BackgroundColors.CYAN}{rfe_selected_features}{_runtime.Style.RESET_ALL}",
                config=config,
            )
        else:  # If RFE features were not extracted
            print(
                f"{_runtime.BackgroundColors.YELLOW}Proceeding without RFE features for"
                f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(file_path)}{_runtime.Style.RESET_ALL}"
            )

        extra_trees_selected_features = _runtime.extract_extra_trees_features(
            file_path, config=config
        )  # Extract Extra Trees features
        if extra_trees_selected_features:  # If Extra Trees features were successfully extracted
            _runtime.verbose_output(
                f"{_runtime.BackgroundColors.GREEN}Extra Trees Selected Features - {len(extra_trees_selected_features)}"
                f" features: {_runtime.BackgroundColors.CYAN}{extra_trees_selected_features}{_runtime.Style.RESET_ALL}",
                config=config,
            )
        else:  # Report disabled or absent Extra Trees feature mode
            print(
                f"{_runtime.BackgroundColors.YELLOW}Proceeding without Extra Trees features for"
                f" {_runtime.BackgroundColors.CYAN}{_runtime.os.path.basename(str(file_path))}{
                    _runtime.Style.RESET_ALL
                }"
            )  # Log Extra Trees absence

        return (
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
        )  # Return the extracted features
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
