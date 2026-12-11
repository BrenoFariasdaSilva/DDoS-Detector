"""Classifier hyperparameters for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from colorama import Style
from pathlib import Path
from typing import Any
from typing import Optional
from typing import Tuple
from typing import cast
from utils.hpo_stacking import DEFAULT_POLICY as HPO_DEFAULT_POLICY
from utils.hpo_stacking import POLICIES as HPO_POLICIES
from utils.hpo_stacking import SCOPED_POLICIES as HPO_SCOPED_POLICIES
from utils.hpo_stacking import read_legacy_rows
from utils.hpo_stacking import read_rows as read_hpo_rows
import ast
import hashlib
import json
import os
import pandas as pd


def filter_matching_hyperparams(
    df: pd.DataFrame,
    csv_path: str,
    config: dict,
    *,
    entrypoint_path: str,
    resolve_dataset_root_path: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
) -> pd.DataFrame:
    """
    Filter hyperparameter optimization rows by normalized dataset path for combined files evaluation mode.

    :param df: DataFrame loaded from the hyperparameter optimization CSV file.
    :param csv_path: Full path to the dataset CSV file being processed.
    :param config: Configuration dictionary for verbose output.
    :return: Filtered DataFrame of matching rows, or empty DataFrame if no match found.
    """
    try:
        if "dataset_path" not in df.columns:  # Combined-files matching requires an explicit dataset directory identity.
            return pd.DataFrame()  # Return no matches when the artifact cannot identify its dataset path.

        repository_root = (
            Path(entrypoint_path).resolve().parent
        )  # Resolve relative artifact paths from the repository root used by the application.
        runtime_path = Path(
            str(csv_path).strip()
        ).expanduser()  # Normalize the representative runtime path without changing the raw input.
        if not runtime_path.is_absolute():  # Resolve relative runtime inputs using the same repository-root convention.
            runtime_path = (
                repository_root / runtime_path
            )  # Build the complete runtime path before directory normalization.
        normalized_runtime_path = os.path.normcase(
            str(resolve_dataset_root_path(str(runtime_path)))
        )  # Normalize the representative file to its complete dataset-directory path.

        normalized_artifact_paths: list[str | None] = (
            []
        )  # Store comparison-only paths without modifying the dataframe's raw dataset_path values.
        for raw_dataset_path in df["dataset_path"]:  # Normalize each artifact dataset directory deterministically.
            if pd.isna(raw_dataset_path) or not str(raw_dataset_path).strip():  # Ignore missing dataset identities.
                normalized_artifact_paths.append(None)  # Preserve row alignment for non-matching missing values.
                continue  # Continue with the next artifact row.
            artifact_path = Path(
                str(raw_dataset_path).strip()
            ).expanduser()  # Normalize user-home syntax and redundant path text.
            if not artifact_path.is_absolute():  # Resolve relative artifact paths from the verified repository root.
                artifact_path = repository_root / artifact_path  # Build the complete artifact dataset path.
            normalized_artifact_paths.append(
                os.path.normcase(str(resolve_dataset_root_path(str(artifact_path))))
            )  # Normalize directory intent, dot components, and trailing separators.

        normalized_dataset_paths = pd.Series(
            normalized_artifact_paths, index=df.index, dtype="object"
        )  # Align comparison-only normalized paths with the original rows.
        path_match = cast(
            pd.DataFrame, df.loc[normalized_dataset_paths == normalized_runtime_path, :]
        )  # Compare complete normalized dataset paths for equality.
        verbose_output(
            f"[DEBUG] filter_matching_hyperparams: matched {len(path_match)} row(s) by normalized dataset_path",
            config=config,
        )  # Log the deterministic combined-files match count.
        return path_match  # Return only exact normalized dataset-path matches.
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_hyperparameter_optimization_results(
    csv_path,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    filter_matching_hyperparams: Callable[..., Any],
    selected_row_runtime_seconds: Callable[..., Any],
    send_exception_via_telegram: Any,
    store_runtime_phase_value: Callable[..., Any],
    verbose_output: Callable[..., Any],
):
    """
    Extract hyperparameter optimization results for a specific dataset file.

    Looks for the HYPERPARAMETERS_FILENAME file in the "Classifiers_Hyperparameters"
    subdirectory relative to the dataset CSV file. Matches the normalized dataset
    path in combined mode and the current base_csv filename in separate mode.

    This function extracts **only the best hyperparameters** for each classifier
    that corresponds to the current file being processed.

    :param csv_path: Path to the dataset CSV file being processed.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary mapping model names to their best hyperparameters, or None if not found.
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        config.setdefault("stacking", {})[
            "hyperparameter_optimization_runtime_s_by_model"
        ] = {}  # Reset HP timings for this dataset context.
        stack_cfg = config.get("stacking", {})
        policy = stack_cfg.get("hpo_artifact_policy", HPO_DEFAULT_POLICY)
        if policy not in HPO_POLICIES:
            raise ValueError("stacking.hpo_artifact_policy must be exact_or_single, exact or legacy_single")
        if policy in HPO_SCOPED_POLICIES:
            # The unscoped API cannot select a modern row without actual features and split.
            if stack_cfg.get("combined_files_evaluation", True) and read_hpo_rows(csv_path, config):
                print(
                    "HPO: per-file optimized parameters are unavailable for combined-scope stacking; skipping optimized"
                    " mode"
                )
            return None
        if stack_cfg.get("combined_files_evaluation", True):
            print("Legacy HPO: combined scope cannot be proven; skipping optimized mode")
            return None
        hyperparams_path, matching_rows, source_method = read_legacy_rows(csv_path, config, filter_matching_hyperparams)
        if not matching_rows:
            return None
        print(
            f"WARNING: explicitly opted-in legacy HPO from {hyperparams_path}; source={source_method}; ordered"
            " features, split and provenance are unverified"
        )
        base_filename = os.path.basename(csv_path)

        results = {}  # Initialize dictionary to hold parsed results per model
        for row in matching_rows:  # Iterate over each matching legacy row
            try:  # Try to parse each row
                model = row.get("model") or row.get("Model")  # Try common column names for model identifier
                if not model:  # If model identifier is missing
                    continue  # Skip invalid rows

                best_params_raw = (
                    row.get("best_params") or row.get("best_params_json") or row.get("best_params_str")
                )  # Try common column names for best_params
                best_params = None  # Default if parsing fails or value missing
                if (
                    isinstance(best_params_raw, str) and best_params_raw.strip()
                ):  # If best_params_raw is a non-empty string
                    try:  # Try to parse best_params as JSON first
                        best_params = json.loads(best_params_raw)  # Parse JSON string if possible
                    except Exception:  # If JSON parsing fails, try ast.literal_eval as a fallback
                        _exit_if_coordinator_memory_exhaustion()
                        try:  # Try to parse using ast.literal_eval
                            best_params = ast.literal_eval(best_params_raw)  # Safely evaluate string to Python literal
                        except Exception:  # If both parsing attempts fail
                            _exit_if_coordinator_memory_exhaustion()
                            best_params = None  # Leave as None if parsing fails

                optimization_runtime_seconds = selected_row_runtime_seconds(
                    pd.Series(row), ["elapsed_time_s"]
                )  # Resolve HP optimization timing from the same matched row.
                if optimization_runtime_seconds is None:  # Warn when the matched HP row has no trusted timing field.
                    print(
                        f"{BackgroundColors.YELLOW}Warning: Hyperparameter optimization time unavailable for"
                        f" {BackgroundColors.CYAN}{model}{BackgroundColors.YELLOW} in"
                        f" {BackgroundColors.CYAN}{hyperparams_path}{BackgroundColors.YELLOW}; leaving stacking timing"
                        f" empty.{Style.RESET_ALL}"
                    )  # Report unavailable HP timing without fabricating a value.
                else:  # Persist exact matched-row HP timing for result construction.
                    store_runtime_phase_value(
                        config,
                        "hyperparameter_optimization_runtime_s_by_model",
                        str(model),
                        optimization_runtime_seconds,
                    )  # Store HP timing under artifact model name.

                results[str(model)] = {
                    "best_params": best_params,
                    "elapsed_time_s": optimization_runtime_seconds,
                    "source_feature_set": source_method,
                    "source_row_sha256": (
                        hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
                    ),
                    "experiment_id": None,
                    "source_artifact": str(hyperparams_path),
                }
            except Exception:  # Catch any unexpected errors during row parsing
                _exit_if_coordinator_memory_exhaustion()
                continue  # Skip problematic rows silently

        verbose_output(
            f"{BackgroundColors.GREEN}Loaded {BackgroundColors.CYAN}{len(results)}{BackgroundColors.GREEN}"
            f" hyperparameter optimization results for {BackgroundColors.CYAN}{base_filename}{BackgroundColors.GREEN}"
            f" from: {BackgroundColors.CYAN}{hyperparams_path}{Style.RESET_ALL}",
            config=config,
        )
        return results  # Return the normalized results mapping
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def apply_hyperparameters_to_models(
    hyperparams_map,
    models_map,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    normalize: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Apply hyperparameter mappings to instantiated models.

    This function attempts to match keys from the hyperparameter mapping
    to the model names in the provided models dictionary. Matching is
    attempted in the following order: exact match, case-insensitive
    match, and normalized (alphanumeric-only) match. When a matching
    entry is found and the corresponding value is a valid dictionary of
    hyperparameters, they are applied to the estimator using set_params.
    Errors during matching or parameter application are handled
    gracefully and reported via verbose_output.

    :param hyperparams_map: Mapping of model name -> hyperparameter dict
    :param models_map: Mapping of model name -> instantiated estimator
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Updated models_map with applied hyperparameters where possible
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Starting to apply hyperparameters to models...{Style.RESET_ALL}", config=config
        )  # Inform user that application is starting

        if not hyperparams_map:  # Nothing to apply
            return models_map  # Return models unchanged

        hp_keys = list(hyperparams_map.keys())  # List of provided model names
        hp_normalized = {k: normalize(k) for k in hp_keys}  # Normalized lookup for matching

        for model_name, model in models_map.items():  # Iterate over each instantiated model
            try:  # Try to match hyperparameters to this model
                params = None  # Default if not found

                if model_name in hyperparams_map:  # Attempt exact match
                    params = hyperparams_map[model_name]  # Exact match found
                else:  # Try case-insensitive and normalized matches
                    lower_matches = [k for k in hp_keys if k.lower() == model_name.lower()]  # Case-insensitive match
                    if lower_matches:  # If case-insensitive match found
                        params = hyperparams_map[lower_matches[0]]  # Use the matched parameters
                    else:  # Try normalized match
                        norm = normalize(model_name)  # Compute normalized name
                        norm_matches = [k for k, nk in hp_normalized.items() if nk == norm]  # Normalized match
                        if norm_matches:  # If normalized match found
                            params = hyperparams_map[norm_matches[0]]  # Use the matched parameters

                if params is None:  # No parameters for this model
                    continue  # Skip to next model

                if isinstance(params, str):  # Parameters stored as string
                    try:  # Try JSON decode
                        params = json.loads(params)  # Parse JSON if possible
                    except Exception:  # Fallback to literal evaluation
                        _exit_if_coordinator_memory_exhaustion()
                        try:  # Try to parse using ast.literal_eval
                            params = ast.literal_eval(params)  # Safely evaluate string to Python literal
                        except Exception:  # If both parsing attempts fail
                            _exit_if_coordinator_memory_exhaustion()
                            params = None  # Leave as None if parsing fails

                if not isinstance(params, dict):  # Ensure parameters are valid dictionary
                    verbose_output(
                        f"{BackgroundColors.YELLOW}Warning: Parsed hyperparameters for"
                        f" {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW} are not a dict."
                        f" Skipping.{Style.RESET_ALL}",
                        config=config,
                    )
                    continue  # Skip invalid parameter entries

                try:  # Try applying parameters
                    guarded_n_jobs = config.get("evaluation", {}).get(
                        "n_jobs", 1
                    )  # Read the currently effective n_jobs to preserve any resource guard overrides
                    if (
                        guarded_n_jobs == 1 and "n_jobs" in params
                    ):  # Prevent hyperparameter CSV from overriding the resource guard n_jobs=1 setting
                        params = {
                            k: v for k, v in params.items() if k != "n_jobs"
                        }  # Strip n_jobs from params to preserve the RAM-based safety limit
                        verbose_output(
                            f"{BackgroundColors.YELLOW}[RESOURCE GUARD] Stripped n_jobs from hyperparameters for"
                            f" {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW} to preserve n_jobs=1 safety"
                            f" limit.{Style.RESET_ALL}",
                            config=config,
                        )  # Inform operator that n_jobs was removed from hyperparameters for OOM safety
                    model.set_params(**params)  # Apply parameters to estimator
                    verbose_output(
                        f"{BackgroundColors.GREEN}Applied hyperparameters to"
                        f" {BackgroundColors.CYAN}{model_name}{Style.RESET_ALL}",
                        config=config,
                    )  # Inform success
                except Exception as e:  # If applying fails
                    _exit_if_coordinator_memory_exhaustion()
                    print(
                        f"{BackgroundColors.YELLOW}Failed to apply hyperparameters to"
                        f" {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW}: {e}{Style.RESET_ALL}"
                    )  # Warn user
            except Exception:  # Catch any unexpected errors for this model
                _exit_if_coordinator_memory_exhaustion()
                continue  # Skip problematic entries silently

        return models_map  # Return updated model mapping
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def resolve_hyperparameters_for_model(
    model_name: str, hyperparams_map: dict, *, normalize: Callable[..., Any]
) -> Optional[dict]:
    """
    Resolve optimized parameters for one classifier.

    :param model_name: Configured classifier name.
    :param hyperparams_map: Mapping of artifact classifier names to parameter dictionaries.
    :return: Parameter dictionary for the classifier, or None when unavailable.
    """
    if not hyperparams_map:  # Return no optimized parameters when the artifact mapping is empty.
        return None  # Return no optimized parameters.

    params = hyperparams_map.get(model_name, None)  # Prefer exact classifier-name matches from the artifact.
    if params is None:  # Try case-insensitive matching when an exact key is unavailable.
        lower_matches = [
            key for key in hyperparams_map.keys() if str(key).lower() == model_name.lower()
        ]  # Build case-insensitive candidate keys.
        params = (
            hyperparams_map[lower_matches[0]] if lower_matches else None
        )  # Use the first case-insensitive match when present.

    if params is None:  # Try normalized matching when case-insensitive matching is unavailable.
        normalized_model_name = normalize(model_name)  # Normalize the configured classifier name.
        normalized_matches = [
            key for key in hyperparams_map.keys() if normalize(key) == normalized_model_name
        ]  # Build normalized candidate keys.
        params = (
            hyperparams_map[normalized_matches[0]] if normalized_matches else None
        )  # Use the first normalized match when present.

    if isinstance(params, str):  # Decode serialized parameter dictionaries from CSV artifacts.
        try:  # Prefer JSON for exported artifact payloads.
            params = json.loads(params)  # Decode JSON parameters.
        except Exception:  # Fall back to Python literal parsing for legacy payloads.
            _exit_if_coordinator_memory_exhaustion()
            try:  # Parse legacy literal dictionaries safely.
                params = ast.literal_eval(params)  # Decode Python-literal parameters.
            except Exception:  # Treat undecodable payloads as unavailable.
                _exit_if_coordinator_memory_exhaustion()
                params = None  # Normalize invalid serialized parameters.

    if not isinstance(params, dict):  # Reject missing or invalid parameter payloads.
        return None  # Return no optimized parameters for this classifier.

    return dict(params)  # Return a defensive copy of the optimized parameters.


def build_optimized_hyperparameter_models(
    file_path: str,
    config: Optional[dict],
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    derive_experiment_run_seed: Callable[..., Any],
    extract_hyperparameter_optimization_results: Callable[..., Any],
    get_current_experiment_run: Callable[..., Any],
    get_models: Callable[..., Any],
    normalize: Callable[..., Any],
    resolve_hyperparameters_for_model: Callable[..., Any],
) -> Tuple[dict, dict]:
    """
    Build optimized models for classifiers with valid artifacts.

    :param file_path: Dataset file path used to locate the hyperparameter artifact.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Tuple of optimized model mapping and applied parameter mapping.
    """
    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    optimized_models: dict[str, Any] = {}  # Accumulate classifiers with valid optimized parameters.
    config.setdefault("stacking", {})["legacy_hpo_sources"] = {}
    optimized_params: dict[str, dict] = {}  # Accumulate applied parameter dictionaries by classifier.
    active_models = get_models(config=config)  # Resolve enabled classifiers through the existing filtering logic.
    if config.get("stacking", {}).get("combined_files_evaluation", True):
        from utils.stacking.dataset_hpo import build_models

        return build_models(file_path, config, active_models, config["stacking"].get("_hpo_target_features", {}))
    hp_results_raw = extract_hyperparameter_optimization_results(
        file_path, config=config
    )  # Load matching hyperparameter artifact rows for this context.

    if not hp_results_raw:  # Warn when no artifact data exists for the requested optimized branch.
        print(
            f"{BackgroundColors.YELLOW}[WARNING] Optimized hyperparameter branch skipped for"
            f" {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}: no matching artifact rows were"
            f" found.{Style.RESET_ALL}"
        )  # Report missing optimized artifact rows.
        return optimized_models, optimized_params  # Return empty optimized mappings.

    hp_params_map = {
        key: value.get("best_params") if isinstance(value, dict) else value for key, value in hp_results_raw.items()
    }  # Extract best parameter payloads by artifact classifier name.

    for model_name, model in active_models.items():  # Iterate active classifiers in configured order.
        params = resolve_hyperparameters_for_model(
            model_name, hp_params_map
        )  # Resolve valid parameters for this exact classifier.
        if params is None:  # Skip optimized mode for classifiers without valid parameters.
            print(
                f"{BackgroundColors.YELLOW}[WARNING] Optimized hyperparameter branch skipped for"
                f" {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW}: no valid matching optimized-parameter"
                f" artifact exists for {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}"
            )  # Report classifier-specific skip reason.
            continue  # Continue with the next classifier.

        guarded_n_jobs = config.get("evaluation", {}).get("n_jobs", 1)  # Read the effective n_jobs resource setting.
        if (
            guarded_n_jobs == 1 and "n_jobs" in params
        ):  # Preserve resource guard when optimized artifacts include n_jobs.
            params = {
                key: value for key, value in params.items() if key != "n_jobs"
            }  # Remove n_jobs from optimized parameters.
            print(
                f"{BackgroundColors.YELLOW}[RESOURCE GUARD] Stripped n_jobs from optimized hyperparameters for"
                f" {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW} to preserve n_jobs=1 safety"
                f" limit.{Style.RESET_ALL}"
            )  # Report resource-guard parameter removal.
        if "random_state" in params:  # Vary only optimized estimators that already expose random_state.
            params["random_state"] = derive_experiment_run_seed(
                int(params["random_state"]), get_current_experiment_run(config)
            )  # Apply the deterministic run-specific seed.

        try:  # Apply the optimized parameters to the classifier instance.
            model.set_params(**params)  # Apply optimized parameters.
        except Exception as e:  # Skip this optimized classifier when parameters are incompatible.
            _exit_if_coordinator_memory_exhaustion()
            print(
                f"{BackgroundColors.YELLOW}[WARNING] Optimized hyperparameter branch skipped for"
                f" {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW}: parameters could not be applied"
                f" ({e}).{Style.RESET_ALL}"
            )  # Report incompatible optimized parameters.
            continue  # Continue with the next classifier.

        optimized_models[model_name] = model  # Store the optimized classifier instance.
        optimized_params[model_name] = params  # Store the applied optimized parameters.
        raw = next((value for key, value in hp_results_raw.items() if normalize(key) == normalize(model_name)), None)
        if isinstance(raw, dict) and raw.get("source_feature_set"):
            config["stacking"]["legacy_hpo_sources"][model_name] = {
                key: value for key, value in raw.items() if key != "best_params"
            }

    if not optimized_models:  # Warn when every optimized classifier branch was rejected.
        print(
            f"{BackgroundColors.YELLOW}[WARNING] Optimized hyperparameter branch skipped for"
            f" {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}: no enabled classifier had valid applicable"
            f" optimized parameters.{Style.RESET_ALL}"
        )  # Report that optimized mode is unavailable.

    return optimized_models, optimized_params  # Return only classifiers with verified optimized parameters.
