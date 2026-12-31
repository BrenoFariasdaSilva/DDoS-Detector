"""Run configuration for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from training_progress import DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES
from typing import Any
from typing import Optional
from utils.oom_policy import resolve_restart_policy
from utils.skip_combinations import build_alias_lookup
from utils.skip_combinations import compile_only_combination_rules
from utils.skip_combinations import compile_skip_combination_rules
from utils.stacking import cache_storage
from utils.stacking import cli_config
from utils.stacking import pending_sort, run_selection
from utils.stacking.gradient_prediction import validate_gradient_prediction_rows
from utils.stacking.gradient_training import validate_gradient_training_workers
from utils.stacking.random_forest_prediction import resolve_rf_prediction_settings
from utils.stacking.target_resolution import configure_target
import argparse
import copy
import math
import numpy as np
import pandas as pd
import re


def validate_cached_rerun_count(
    value: Any, source: str = '--rerun-cached-experiments', *, parse_persisted_experiment_run_value: Callable[..., Any]
) -> int:
    """
    Validate the requested cached rerun target run count.

    :param value: Requested cached rerun target run count.
    :param source: User-facing setting name used in validation errors.
    :return: Validated positive target run count.
    """
    try:  # Parse exact integer text supplied by argparse or configuration.
        count_value = parse_persisted_experiment_run_value(
            value, source
        )  # Reuse strict integer parsing without silent coercion.
    except ValueError as exc:  # Convert validation failures to argparse-compatible errors.
        raise argparse.ArgumentTypeError(
            f"{source} must be a positive integer"
        ) from exc  # Surface clear CLI validation failure.
    if count_value < 1:  # Reject zero and negative rerun counts.
        raise argparse.ArgumentTypeError(
            f"{source} must be a positive integer"
        )  # Surface clear CLI validation failure.
    return count_value  # Return validated complete-rerun count.


def resolve_cached_rerun_count(
    config: Optional[dict] = None, *, CONFIG: dict, validate_cached_rerun_count: Callable[..., Any]
) -> int:
    """
    Resolve the configured cached rerun target run count.

    :param config: Runtime configuration dictionary.
    :return: Zero when disabled, otherwise positive target run count.
    """
    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    raw_count = config.get("stacking", {}).get(
        "rerun_cached_experiments", 0
    )  # Read cached rerun setting from stacking config.
    if (
        raw_count is None or raw_count is False or raw_count == 0
    ):  # Treat absent and disabled values as normal execution.
        return 0  # Return disabled rerun count.
    if raw_count is True:  # Preserve current flag-only semantics from the first implementation.
        return 1  # Return one complete rerun.
    return validate_cached_rerun_count(
        raw_count, "stacking.rerun_cached_experiments"
    )  # Return validated configured count.


def parse_persisted_experiment_run_value(
    value: Any, source: str = 'experiment_run', *, validate_experiment_runs: Callable[..., Any]
) -> int:
    """
    Parse one persisted experiment run value without lossy conversion.

    :param value: Persisted CSV scalar value.
    :param source: User-facing source label used in validation errors.
    :return: Validated run index.
    """
    if value is None:  # Reject missing persisted run values.
        raise ValueError(
            f"{source} must be an integer greater than or equal to 1"
        )  # Raise the same run validation contract.
    if isinstance(value, bool) or isinstance(value, np.bool_):  # Reject boolean CSV values explicitly.
        raise ValueError(
            f"{source} must be an integer greater than or equal to 1"
        )  # Prevent bool from passing as an integer.
    if isinstance(value, (int, np.integer)):  # Accept native and NumPy integer scalars.
        return validate_experiment_runs(int(value), source)  # Validate the parsed integer.
    if isinstance(value, (float, np.floating)):  # Inspect float scalars read by pandas from CSV files.
        if (
            not math.isfinite(float(value)) or not float(value).is_integer()
        ):  # Reject NaN, infinity, and fractional values.
            raise ValueError(
                f"{source} must be an integer greater than or equal to 1"
            )  # Avoid truncating invalid numeric values.
        return validate_experiment_runs(int(value), source)  # Accept only integer-valued floats produced by CSV typing.
    if isinstance(value, str):  # Parse text values that originate from CSV cells.
        text_value = value.strip()  # Normalize surrounding whitespace without altering content.
        if not re.fullmatch(r"[+-]?\d+", text_value):  # Accept only exact integer text.
            raise ValueError(
                f"{source} must be an integer greater than or equal to 1"
            )  # Reject fractional, boolean, empty, and malformed text.
        return validate_experiment_runs(int(text_value), source)  # Validate the exact integer text.
    try:  # Detect pandas missing scalar sentinels for less common dtypes.
        if pd.isna(value):  # Treat pandas NA and NaT as invalid persisted run metadata.
            raise ValueError(
                f"{source} must be an integer greater than or equal to 1"
            )  # Reject missing persisted values.
    except TypeError:  # Preserve the generic invalid-type failure for container-like values.
        pass  # Continue to the final validation failure.
    raise ValueError(
        f"{source} must be an integer greater than or equal to 1"
    )  # Reject unsupported persisted value types.


def build_experiment_run_config(
    config: dict,
    experiment_run: int,
    *,
    derive_experiment_run_seed: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
) -> dict:
    """
    Build a runtime configuration for one experiment run.

    :param config: Base runtime configuration dictionary.
    :param experiment_run: One-based experiment run index.
    :return: Isolated runtime configuration for the requested run.
    """
    run_index = validate_experiment_runs(experiment_run, "stacking.experiment_run")  # Validate the requested run index.
    run_config = copy.deepcopy(config)  # Isolate nested seed and run metadata mutations.
    stacking_cfg = run_config.setdefault("stacking", {})  # Resolve stacking configuration section.
    stacking_cfg["experiment_run"] = (
        run_index  # Store current run counter without changing logical experiment identity.
    )
    base_evaluation_seed = int(
        config.get("evaluation", {}).get("random_state", 42)
    )  # Read configured evaluation seed before per-run derivation.
    run_seed = derive_experiment_run_seed(
        base_evaluation_seed, run_index
    )  # Derive deterministic run-specific evaluation seed.
    run_config.setdefault("evaluation", {})[
        "random_state"
    ] = run_seed  # Apply run-specific split and estimator fallback seed.
    dataset_seed = config.get("dataset", {}).get(
        "random_state", base_evaluation_seed
    )  # Read dataset seed with evaluation fallback.
    automl_seed = config.get("automl", {}).get(
        "random_state", base_evaluation_seed
    )  # Read AutoML seed with evaluation fallback.
    tsne_seed = config.get("tsne", {}).get(
        "random_state", base_evaluation_seed
    )  # Read t-SNE seed with evaluation fallback.
    explainability_seed = config.get("explainability", {}).get(
        "random_state", base_evaluation_seed
    )  # Read explainability seed with evaluation fallback.
    run_config.setdefault("dataset", {})["random_state"] = derive_experiment_run_seed(
        int(base_evaluation_seed if dataset_seed is None else dataset_seed), run_index
    )  # Apply run-specific dataset seed.
    run_config.setdefault("automl", {})["random_state"] = derive_experiment_run_seed(
        int(base_evaluation_seed if automl_seed is None else automl_seed), run_index
    )  # Apply run-specific AutoML seed.
    run_config.setdefault("tsne", {})["random_state"] = derive_experiment_run_seed(
        int(base_evaluation_seed if tsne_seed is None else tsne_seed), run_index
    )  # Apply run-specific t-SNE seed.
    run_config.setdefault("explainability", {})["random_state"] = derive_experiment_run_seed(
        int(base_evaluation_seed if explainability_seed is None else explainability_seed), run_index
    )  # Apply run-specific explainability sampling seed.
    for model_config in run_config.get(
        "models", {}
    ).values():  # Update configured estimator seeds that actually expose random_state.
        if isinstance(model_config, dict) and "random_state" in model_config:  # Preserve models without seed support.
            model_config["random_state"] = derive_experiment_run_seed(
                int(model_config["random_state"]), run_index
            )  # Apply deterministic per-run estimator seed.
    return run_config  # Return isolated run-specific configuration.


def resolve_skip_combination_rules_source(file_config: dict, cli_args: Any) -> str:
    """
    Resolve skip-combination precedence source.

    :param file_config: Raw configuration loaded from YAML.
    :param cli_args: Parsed CLI arguments or None.
    :return: Source label for logging.
    """
    if (
        cli_args is not None and getattr(cli_args, "skip_combination", None) is not None
    ):  # Detect explicit repeatable CLI rules.
        return "CLI"  # Report CLI replacement source.
    if isinstance(file_config, dict) and "skip_combinations" in file_config.get(
        "stacking", {}
    ):  # Detect YAML-provided rule list.
        return "YAML"  # Report YAML source.
    return "Default"  # Report internal default source.


def merge_configs(
    defaults,
    file_config,
    cli_args,
    *,
    SKIP_RULE_CLASSIFIER_ALIASES: Any,
    SKIP_RULE_FEATURE_ALIASES: Any,
    SKIP_RULE_HYPERPARAMETER_ALIASES: Any,
    apply_automl_only_mode: Callable[..., Any],
    apply_stacking_only_mode: Callable[..., Any],
    deep_merge_dicts: Callable[..., Any],
    resolve_only_combination_rules_source: Callable[..., Any],
    resolve_skip_combination_rules_source: Callable[..., Any],
    send_exception_via_telegram: Any,
    validate_cached_rerun_count: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
    validate_feature_extraction_n_jobs: Callable[..., Any],
    validate_feature_set_workers: Callable[..., Any],
    validate_training_progress_interval_minutes: Callable[..., Any],
):
    """
    Merge configurations with priority: CLI > file > defaults.

    :param defaults: Default configuration dictionary
    :param file_config: Configuration from file
    :param cli_args: Parsed CLI arguments
    :return: Merged configuration dictionary
    """
    try:
        config = deep_merge_dicts(defaults, file_config)  # Merge file config into defaults
        config.setdefault("stacking", {})["random_forest_performance"] = resolve_rf_prediction_settings(
            config, cli_args
        )
        gb_settings = config["stacking"].setdefault("gradient_boosting_performance", {})
        gb_rows = getattr(cli_args, "gb_prediction_block_rows", None)
        gb_settings["prediction_block_rows"] = validate_gradient_prediction_rows(
            gb_settings.get("prediction_block_rows", "auto") if gb_rows is None else gb_rows
        )
        gb_train_workers = getattr(cli_args, "gb_training_workers", None)
        gb_settings["training_workers"] = validate_gradient_training_workers(
            gb_settings.get("training_workers", "auto") if gb_train_workers is None else gb_train_workers
        )

        from utils.provenance_options import resolve

        # A saved configuration must never grant consent on a subsequent invocation.
        config["stacking"].pop("_allow_generator_holdout", None)
        policy = resolve(config, cli_args).policy
        if policy == "strict" or "provenance" in config:
            config.setdefault("provenance", {})["policy"] = policy

        classification_mode = config.get("execution", {}).get(
            "classification_mode", None
        )  # Read classification_mode from config if present
        if classification_mode is not None:  # If classification_mode was explicitly set in config
            _LEGACY_MODES = {
                "binary": "separate_files",
                "multiclass": "combined_files",
                "multi-class": "combined_files",
            }  # Backward compatibility map for legacy execution mode names
            config["execution"]["execution_mode"] = _LEGACY_MODES.get(
                classification_mode, classification_mode
            )  # Normalize legacy mode name to canonical value before assigning

        run_selection.apply_selection(config, cli_args)
        cache_storage.statistics_enabled(config)  # Reject invalid report configuration before training.
        if not isinstance(config.get("stacking", {}).get("keep_trained_models", False), bool):
            raise ValueError("stacking.keep_trained_models must be a boolean")
        if cli_args is None:  # If no CLI args
            pending_sort.apply_cli_policy(config, None)
            config = apply_stacking_only_mode(config)  # Apply a stacking-only setting supplied by config.yaml.
            config = apply_automl_only_mode(config)  # Apply an AutoML-only setting supplied by config.yaml.
            config.setdefault("stacking", {})["experiment_runs"] = validate_experiment_runs(
                config.get("stacking", {}).get("experiment_runs", 1)
            )  # Normalize the YAML-over-default run count.
            validate_feature_extraction_n_jobs(
                config.get("evaluation", {}).get("feature_extraction_n_jobs", 1)
            )  # Validate the effective file or default feature extraction setting.
            config.setdefault("evaluation", {})["feature_set_workers"] = validate_feature_set_workers(
                config.get("evaluation", {}).get("feature_set_workers", None)
            )  # Normalize the effective persistent process mapping
            config["evaluation"]["training_progress_interval_minutes"] = validate_training_progress_interval_minutes(
                config["evaluation"].get(
                    "training_progress_interval_minutes", DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES
                )
            )  # Validate the YAML-over-default progress interval.
            skip_source = resolve_skip_combination_rules_source(
                file_config, cli_args
            )  # Resolve skip-rule source without CLI overrides.
            only_source = resolve_only_combination_rules_source(
                file_config, cli_args
            )  # Resolve only-rule source without CLI overrides.
            skip_alias_lookup = build_alias_lookup(
                SKIP_RULE_FEATURE_ALIASES, SKIP_RULE_CLASSIFIER_ALIASES, SKIP_RULE_HYPERPARAMETER_ALIASES
            )  # Build skip-rule aliases from runtime names.
            config.setdefault("stacking", {})[
                "skip_combinations_source"
            ] = skip_source  # Store user-readable skip-rule source.
            config["stacking"]["compiled_skip_combinations"] = compile_skip_combination_rules(
                config.get("stacking", {}).get("skip_combinations", []), skip_source, skip_alias_lookup
            )  # Parse skip rules once before datasets load.
            config["stacking"]["only_combinations_source"] = only_source  # Store user-readable only-rule source.
            config["stacking"]["compiled_only_combinations"] = compile_only_combination_rules(
                config.get("stacking", {}).get("only_combinations", []), only_source, skip_alias_lookup
            )  # Parse allowlist rules once before datasets load.
            resolve_restart_policy(config, "stacking")  # Validate recovery policy before experiments begin.
            configure_target(config, None)
            return config  # Return merged config

        cli_config.apply_execution_overrides(config, cli_args)

        cli_config.apply_resource_and_cache_overrides(
            config,
            cli_args,
            validate_feature_extraction_n_jobs,
            validate_feature_set_workers,
            validate_cached_rerun_count,
            validate_experiment_runs,
            validate_training_progress_interval_minutes,
        )
        pending_sort.apply_cli_policy(config, cli_args)

        cli_config.apply_feature_and_memory_overrides(config, cli_args)

        config = apply_stacking_only_mode(config)  # Enforce the isolated pipeline after every CLI override is resolved.
        config = apply_automl_only_mode(
            config
        )  # Enforce the isolated AutoML pipeline after every CLI override is resolved.
        validate_feature_extraction_n_jobs(
            config.get("evaluation", {}).get("feature_extraction_n_jobs", 1)
        )  # Validate the effective feature extraction setting after CLI precedence is applied.
        config.setdefault("stacking", {})["experiment_runs"] = validate_experiment_runs(
            config.get("stacking", {}).get("experiment_runs", 1)
        )  # Normalize the final repeated-run count after CLI precedence.
        config.setdefault("evaluation", {})["feature_set_workers"] = validate_feature_set_workers(
            config.get("evaluation", {}).get("feature_set_workers", None)
        )  # Normalize the final persistent process mapping after CLI precedence
        config["evaluation"]["training_progress_interval_minutes"] = validate_training_progress_interval_minutes(
            config["evaluation"].get("training_progress_interval_minutes", DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES)
        )  # Normalize the final validated progress interval after CLI precedence.
        skip_source = resolve_skip_combination_rules_source(
            file_config, cli_args
        )  # Resolve final skip-rule source after CLI precedence.
        only_source = resolve_only_combination_rules_source(
            file_config, cli_args
        )  # Resolve final only-rule source after CLI precedence.
        skip_alias_lookup = build_alias_lookup(
            SKIP_RULE_FEATURE_ALIASES, SKIP_RULE_CLASSIFIER_ALIASES, SKIP_RULE_HYPERPARAMETER_ALIASES
        )  # Build skip-rule aliases from runtime names.
        config.setdefault("stacking", {})[
            "skip_combinations_source"
        ] = skip_source  # Store final user-readable skip-rule source.
        config["stacking"]["compiled_skip_combinations"] = compile_skip_combination_rules(
            config.get("stacking", {}).get("skip_combinations", []), skip_source, skip_alias_lookup
        )  # Parse skip rules once before datasets load.
        config["stacking"]["only_combinations_source"] = only_source  # Store final user-readable only-rule source.
        config["stacking"]["compiled_only_combinations"] = compile_only_combination_rules(
            config.get("stacking", {}).get("only_combinations", []), only_source, skip_alias_lookup
        )  # Parse allowlist rules once before datasets load.
        resolve_restart_policy(config, "stacking")  # Validate recovery policy before experiments begin.
        configure_target(config, cli_args)
        if getattr(cli_args, "allow_generator_holdout", False):
            from utils.stacking.synthetic_cache import configure_exploration

            configure_exploration(config)
        return config  # Return final merged configuration
    except run_selection.RunSelectionError:
        raise
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics
