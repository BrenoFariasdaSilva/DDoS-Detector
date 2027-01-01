"""Characterize nested YAML overlays and the in-place Stacking CLI stages without importing the worker."""

import argparse
from functools import partial
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from utils import configuration
from utils.stacking import cli_config
from utils.stacking.planning import FEATURE_SET_WORKER_KEYS


def _merge(base: dict, override: dict) -> dict:
    """Use the same recursive merge policy as stacking.deep_merge_dicts for valid YAML mappings."""
    return configuration.merge_dicts(base, override, _merge)


def _apply(config: dict, *argv: str) -> None:
    """Exercise the three Stacking CLI override stages without planning runs or accessing runtime resources."""

    def extraction_workers(value: int, source: str) -> int:
        """Preserve the worker-count policy and error text from stacking.validate_feature_extraction_n_jobs."""
        return configuration.validate_worker_count(value, f"{source} must be -1 or an integer greater than 0")

    parser = argparse.ArgumentParser()
    cli_config.register_pipeline_options(parser, int, int)
    args = parser.parse_args(argv)
    cli_config.apply_execution_overrides(config, args)
    cli_config.apply_resource_and_cache_overrides(
        config,
        args,
        extraction_workers,
        partial(cli_config.validate_feature_set_workers, FEATURE_SET_WORKER_KEYS=FEATURE_SET_WORKER_KEYS),
        int,
        cli_config.validate_experiment_runs,
        partial(cli_config.validate_training_progress_interval_minutes, math=math),
    )
    cli_config.apply_feature_and_memory_overrides(config, args)


def test_nested_override_order(tmp_path: Path) -> None:
    """An omitted test_augmentation overrides YAML with false, while omitted AutoML retains its YAML value."""
    base: dict[str, Any] = {
        "execution": {"verbose": False},
        "stacking": {"methods": {"automl": True, "augmentation": True}, "oom_recovery": {"enabled": True}},
        "evaluation": {"feature_set_workers": {"full": 1}},
    }
    path = tmp_path / "nested.yaml"
    path.write_text(
        "execution: {verbose: true, test_data_augmentation: true}\n"
        "stacking: {methods: {automl: false}, oom_recovery: {restart_delay_seconds: 9}}\n"
        "evaluation: {feature_set_workers: {pca: 1}}\n",
        encoding="utf-8",
    )
    profile = configuration.read_yaml(path, yaml.safe_load)
    merged = _merge(base, profile)
    assert merged["evaluation"]["feature_set_workers"] == {"full": 1, "pca": 1}
    _apply(
        merged,
        "--disable-augmentation",
        "--feature-set-workers=rfe=1,pca=0",
        "--no-auto-restart-on-oom",
        "--oom-restart-delay=0",
    )
    assert merged["execution"]["verbose"] is True
    assert merged["execution"]["test_data_augmentation"] is False
    assert merged["stacking"]["methods"]["automl"] is False
    assert merged["stacking"]["methods"]["augmentation"] is False
    recovery = merged["stacking"]["oom_recovery"]
    assert recovery["enabled"] is False
    assert isinstance(recovery["restart_delay_seconds"], float) and recovery["restart_delay_seconds"] == 0
    assert merged["stacking"]["auto_restart_on_oom"] is False
    workers = merged["evaluation"]["feature_set_workers"]
    assert workers == dict.fromkeys(FEATURE_SET_WORKER_KEYS, 0) | {"rfe": 1}
    assert all(type(count) is int for count in workers.values())
    assert base["stacking"]["methods"]["augmentation"] is True
    assert profile == configuration.read_yaml(path, yaml.safe_load)


@pytest.mark.parametrize("overlay", [{}, {"stacking": {}}, {"stacking": {"methods": {}}}])
def test_nested_mutation(overlay: dict) -> None:
    """An omitted methods branch aliases defaults, but an explicit empty mapping copies it before CLI mutation."""
    defaults = {"execution": {}, "stacking": {"methods": {"augmentation": True}}}
    merged = _merge(defaults, overlay)
    shared = "methods" not in overlay.get("stacking", {})
    assert (merged["stacking"]["methods"] is defaults["stacking"]["methods"]) is shared
    _apply(merged, "--disable-augmentation")
    assert merged["stacking"]["methods"]["augmentation"] is False
    assert defaults["stacking"]["methods"]["augmentation"] is (not shared)


@pytest.mark.parametrize(
    "option, message",
    [
        ("--n-jobs=0", "--n-jobs must be a non-zero integer"),
        ("--feature-extraction-n-jobs=0", "--feature-extraction-n-jobs"),
        ("--feature-extraction-n-jobs=-2", "--feature-extraction-n-jobs"),
        ("--feature-set-workers=pca=2", "greater than 1"),
        ("--feature-set-workers=pca=1,PCA=0", "Duplicate --feature-set-workers"),
    ],
)
def test_invalid_worker_order(option: str, message: str) -> None:
    """A bad worker assignment leaves prior execution edits intact and prevents later memory overrides."""
    config: dict[str, Any] = {"execution": {}, "evaluation": {"n_jobs": 2}, "memory_watcher": {"enabled": True}}
    with pytest.raises(ValueError, match=message):
        _apply(config, "--verbose", option, "--disable-memory-watcher")
    assert config["execution"]["verbose"] is True
    assert config["evaluation"] == {"n_jobs": 2}
    assert config["memory_watcher"]["enabled"] is True


def test_resource_replacement_order() -> None:
    """Keep estimator and extraction limits separate and allow explicit diagnostic values without starting a watcher."""
    config: dict[str, Any] = {
        "execution": {"low_memory": False},
        "evaluation": {"feature_set_workers": {"full": 1}},
        "memory_watcher": {"enabled": True},
    }
    _apply(
        config,
        "--n-jobs=-2",
        "--feature-extraction-n-jobs=-1",
        "--feature-set-workers=full=1",
        "--feature-set-workers= PCA=1,ga=0",
        "--experiment-runs=3",
        "--training-progress-interval-minutes=0.25",
        "--low-memory",
        "--enable-memory-watcher",
        "--disable-memory-watcher",
        "--memory-watch-interval-seconds=0.5",
        "--memory-watch-threshold-percent=0",
        "--enable-memory-tracemalloc",
    )
    evaluation = config["evaluation"]
    assert evaluation["n_jobs"] == -2 and evaluation["feature_extraction_n_jobs"] == -1
    assert evaluation["feature_set_workers"] == {key: int(key == "pca") for key in FEATURE_SET_WORKER_KEYS}
    assert evaluation["training_progress_interval_minutes"] == 0.25
    assert config["stacking"]["experiment_runs"] == 3 and config["execution"]["low_memory"] is True
    assert config["memory_watcher"] == {
        "enabled": False,
        "sample_interval_seconds": 0.5,
        "system_memory_threshold_percent": 0,
        "capture_tracemalloc": True,
    }


@pytest.mark.parametrize(
    "option",
    ["--experiment-runs=0", "--training-progress-interval-minutes=nan", "--training-progress-interval-minutes=0"],
)
def test_resource_boundaries(option: str) -> None:
    """Reject zero run counts and nonpositive or nonfinite progress periods before training."""
    with pytest.raises(ValueError, match=option.partition("=")[0]):
        _apply({"execution": {}}, option)
