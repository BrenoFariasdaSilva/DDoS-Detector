"""Small adapter for the production cache codec and durable publisher.

No estimator, training entry point, dataset matrix, notification or dashboard is
created here. Both migration entry points use the same existing cache functions.
"""

from contextlib import contextmanager
from functools import partial
from inspect import signature, Parameter
from pathlib import Path
from types import SimpleNamespace
import fcntl
import json
import math
import os
import re
import tempfile
import threading

import numpy as np
import pandas as pd

from utils.stacking import cache_identity, cache_storage, result_metadata, result_serialization
from utils.stacking import defaults, dataset_discovery, evaluation_metrics, final_file_storage

_LOCKS: dict[str, object] = {}
_LOCK_GUARD = threading.RLock()
PHASE_RUNTIME_COLUMNS = [
    "preprocessing_time_s",
    "feature_selection_time_s",
    "hyperparameter_optimization_time_s",
    "training_time_s",
    "inference_time_s",
]


def default_config():
    """Return fresh cache defaults without importing the training application."""
    return {
        "stacking": defaults.get_default_stacking_config(HPO_DEFAULT_POLICY="exact_or_single"),
        "evaluation": {"random_state": 42},
        "execution": {"low_memory": False},
    }


class CacheRuntime:
    """Inject the production codec's explicit dependencies without importing stacking."""

    def __init__(self, config=None):
        self.CONFIG = config or default_config()
        self.Path, self.os, self.pd, self.json = Path, os, pd, json
        self.fcntl, self.threading, self.tempfile = fcntl, threading, tempfile
        self.CACHE_THREAD_LOCKS, self.CACHE_THREAD_LOCKS_GUARD = _LOCKS, _LOCK_GUARD
        self.BackgroundColors = SimpleNamespace(GREEN="", CYAN="", YELLOW="", RED="")
        self.Style = SimpleNamespace(RESET_ALL="")
        self.PHASE_RUNTIME_COLUMNS = PHASE_RUNTIME_COLUMNS
        self._functions = {}
        for module in (result_serialization, result_metadata, cache_identity, final_file_storage, evaluation_metrics):
            for name in (
                "normalize_result_feature_metadata",
                "resolve_boolean_value",
                "has_serialized_value",
                "normalize_metadata_for_json",
                "resolve_persisted_augmentation_ratio",
                "resolve_persisted_data_augmentation_enabled",
                "normalize_stacking_metric_columns",
                "get_cache_results_csv_columns",
                "deserialize_cache_dataframe",
                "build_resume_cache_key",
                "build_cache_identity_from_row",
                "normalize_cache_dataframe",
                "deduplicate_cache_dataframe",
                "prepare_cache_dataframe",
                "normalize_experiment_run_column",
                "flatten_and_serialize_results",
                "validate_cache_result_payload",
            ):
                if hasattr(module, name):
                    self._functions[name] = getattr(module, name)
        # These wrappers supply pandas and all semantic helpers to the pure codec.
        self._functions["normalize_cache_dataframe"] = cache_identity.normalize_cache_dataframe
        self._functions["flatten_and_serialize_results"] = result_metadata.flatten_and_serialize_results

    def _call(self, function, *args, **kwargs):
        for name, parameter in signature(function).parameters.items():
            if parameter.kind == Parameter.KEYWORD_ONLY and name not in kwargs:
                if name == "_runtime":
                    kwargs[name] = self
                elif hasattr(self, name):
                    kwargs[name] = getattr(self, name)
        return function(*args, **kwargs)

    def __getattr__(self, name):
        if name in self._functions:
            bound = partial(self._call, self._functions[name])
            setattr(self, name, bound)
            return bound
        if hasattr(cache_storage, name):
            bound = partial(self._call, getattr(cache_storage, name))
            setattr(self, name, bound)
            return bound
        raise AttributeError(name)

    @staticmethod
    def get_default_stacking_config():
        return defaults.get_default_stacking_config(HPO_DEFAULT_POLICY="exact_or_single")

    @staticmethod
    def validate_experiment_runs(value, source="experiment_run"):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{source} must be an integer greater than or equal to 1")
        return value

    def parse_persisted_experiment_run_value(self, value, source="experiment_run"):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"Invalid {source}")
        if isinstance(value, str):
            if not re.fullmatch(r"[+-]?\d+", value.strip()):
                raise ValueError(f"Invalid {source}")
        elif (
            not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(float(value))
            or not float(value).is_integer()
        ):
            raise ValueError(f"Invalid {source}")
        return self.validate_experiment_runs(int(value), source)

    def get_current_experiment_run(self, config=None):
        return self.validate_experiment_runs((config or self.CONFIG).get("stacking", {}).get("experiment_run", 1))

    @staticmethod
    def resolve_path_represents_directory(value):
        path = Path(value)
        return str(value).replace("\\", "/").endswith("/") or (path.is_dir() if path.exists() else not path.suffix)

    def resolve_dataset_root_path(self, value):
        path = Path(value).resolve()
        return path if self.resolve_path_represents_directory(value) else path.parent

    resolve_canonical_dataset_identity = staticmethod(dataset_discovery.resolve_canonical_dataset_identity)
    build_filename_safe_dataset_identity = staticmethod(dataset_discovery.build_filename_safe_dataset_identity)

    def build_experiment_run_filename(self, filename, experiment_run, legacy=False):
        if legacy:
            return filename
        run = self.validate_experiment_runs(experiment_run)
        path = Path(filename)
        stem = re.sub(r"_Run_\d+$", "", path.stem)
        return f"{stem}_Run_{run}{path.suffix}"

    def get_cache_file_path(self, reference, config=None, **kwargs):
        from utils.stacking.canonical_cache import cache_path

        return str(cache_path(reference, config or self.CONFIG, self, **kwargs))

    get_cache_backup_path = staticmethod(lambda path: f"{path}.bak")
    get_cache_lock_path = staticmethod(lambda path: f"{path}.lock")

    @contextmanager
    def cache_file_lock(self, path, exclusive=True):
        yield from cache_storage.cache_file_lock(path, exclusive, _runtime=self)

    @staticmethod
    def safe_load_json(value):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    def resolve_hyperparameter_mode_from_row(self, row):
        value = row.get("hyperparameter_mode")
        if self.has_serialized_value(value):
            return str(value).strip()
        enabled = self.resolve_boolean_value(row.get("hyperparameters_enabled", False), False)
        return "Optimized Hyperparameters" if enabled else "Default Hyperparameters"

    def resolve_persisted_feature_selection_enabled(self, feature_set, value):
        return (
            False if str(feature_set).strip().lower() == "full features" else self.resolve_boolean_value(value, False)
        )

    @staticmethod
    def add_hardware_column(frame):
        return frame if "Hardware" in frame else frame.assign(Hardware=None)

    @staticmethod
    def feature_columns_without_lstm_metadata(columns):
        return [
            column
            for column in columns
            if str(column) not in {"__stacking_lstm_source_file", "__stacking_lstm_row_order"}
        ]

    @staticmethod
    def coerce_runtime_seconds(value):
        try:
            result = float(value)
            return result if math.isfinite(result) else None
        except (ValueError, TypeError):
            return None

    @staticmethod
    def send_exception_via_telegram(*args, **kwargs):
        return None
