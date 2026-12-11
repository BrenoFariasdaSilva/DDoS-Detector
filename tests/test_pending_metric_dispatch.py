"""Exercise the real scheduling adapters and both outer run expansion paths.

Source-mode tests execute unchanged production function definitions without
importing unrelated classifier libraries. Live-mode tests use the real module.
"""

import argparse
import ast
import copy
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from utils.skip_combinations import filter_models_for_plan_group
from utils.stacking import combined_orchestration, pending_metric_order, pending_sort
from utils.stacking import (
    cache_identity,
    cli_config,
    dataset_discovery,
    planning,
    result_metadata,
    result_serialization,
    runtime_planning,
)
from utils.stacking import run_configuration, worker_experiment_planning, worker_planning_history

ROOT = Path(__file__).resolve().parents[1]
FEATURE = "Full Features"
RUN = 3
ATTACKS = ["BENIGN", "Attack"]
SOURCE_FUNCTIONS = {
    "validate_experiment_runs",
    "validate_cached_rerun_count",
    "resolve_cached_rerun_count",
    "parse_persisted_experiment_run_value",
    "get_current_experiment_run",
    "derive_experiment_run_seed",
    "build_experiment_run_config",
    "resolve_canonical_dataset_identity",
    "resolve_boolean_value",
    "has_serialized_value",
    "safe_load_json",
    "normalize_metadata_for_json",
    "serialize_effective_estimator_parameters",
    "resolve_persisted_augmentation_ratio",
    "build_resume_cache_key",
    "is_lstm_classifier_name",
    "build_feature_process_plan",
    "feature_process_cache_result",
    "build_feature_process_task_runtime_identity",
    "build_feature_process_result_runtime_identity",
    "sort_pending_feature_process_tasks_by_elapsed_time",
    "sort_pending_feature_process_tasks",
    "partition_feature_process_tasks",
    "order_sequential_tasks_by_metrics",
    "build_pending_runtime_estimate_index",
    "resolve_pending_runtime_estimate",
    "resolve_runtime_elapsed_seconds",
    "summarize_runtime_elapsed_seconds",
}


def source_runtime():
    """Bind actual functions with their light dependencies and inert notification seam."""
    source = ROOT / "stacking.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in SOURCE_FUNCTIONS]
    assert {node.name for node in nodes} == SOURCE_FUNCTIONS
    env = dict(
        argparse=argparse,
        copy=copy,
        json=json,
        math=math,
        os=os,
        re=re,
        np=np,
        pd=pd,
        cache_identity=cache_identity,
        cli_config=cli_config,
        dataset_discovery=dataset_discovery,
        run_configuration=run_configuration,
        worker_experiment_planning=worker_experiment_planning,
        worker_planning_history=worker_planning_history,
        runtime_planning=runtime_planning,
        result_serialization=result_serialization,
        result_metadata=result_metadata,
        pending_sort=pending_sort,
        pending_metric_order=pending_metric_order,
        resolve_feature_set_worker_key=planning.resolve_feature_set_worker_key,
        generate_experiment_id=lambda *_: "test-experiment",
        send_exception_via_telegram=Mock(),
        calculate_execution_time=lambda _, seconds: str(seconds),
        CONFIG={},
    )
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    code = ast.Module(body=[future, *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(source), "exec"), env)
    return SimpleNamespace(**env)


@pytest.fixture(params=["source", "live"])
def runtime(request):
    if request.param == "live":
        return pytest.importorskip("stacking", reason="Full stacking runtime dependencies are required")
    return source_runtime()


def make_config(enabled=True, run=RUN):
    return {"stacking": {"pending_sort": {"enabled": enabled}, "experiment_run": run}}


def make_plan(runtime, file, mode="combined_files", ratio=0.25):
    plan = [(FEATURE, False, ratio, name) for name in ("A", "Recovered", "B")]
    if ratio is not None:
        plan[1] = (FEATURE, False, ratio, "C")
    metadata = {FEATURE: {"feature_names": ["a", "b"], "feature_count": 2}}
    ids = {item: index for index, item in enumerate(plan, 10)}
    tasks = runtime.build_feature_process_plan(plan, metadata, 100, file, mode, RUN, ids, 30)
    return plan, metadata, ids, tasks


def make_payload(file, mode="combined_files", config=None):
    return {
        "file": file,
        "execution_mode": mode,
        "attack_types_combined": ATTACKS if mode == "combined_files" else None,
        "feature_mode_names": [FEATURE],
        "config": make_config() if config is None else config,
    }


def result_row(runtime, item, payload, f1, accuracy, **overrides):
    dataset = (
        runtime.resolve_canonical_dataset_identity(payload["file"], True)
        if item["execution_mode"] == "combined_files"
        else os.path.relpath(payload["file"])
    )
    row = {
        "dataset": dataset,
        "execution_mode": item["execution_mode"],
        "data_source": item["data_source_label"],
        "experiment_mode": item["experiment_mode"],
        "augmentation_ratio": item["augmentation_ratio"],
        "attack_types_combined": json.dumps(payload["attack_types_combined"]),
        "feature_set": item["feature_set"],
        "model_name": item["classifier_name"],
        "hyperparameters_enabled": item["hyperparameters_enabled"],
        "experiment_run": item["experiment_run"],
        "features_list": item["expected_feature_names"],
        "n_features": item["expected_n_features"],
        "n_samples_train": 80,
        "n_samples_test": 20,
        "weighted_f1_score": f1,
        "weighted_precision": f1,
        "weighted_recall": f1,
        "fpr": 1 - accuracy,
        "fnr": 1 - accuracy,
        "accuracy": accuracy,
        "elapsed_time_s": 100,
    }
    row.update(overrides)
    return row


def cache_key(runtime, task, payload):
    return runtime.build_resume_cache_key(
        task["execution_mode"],
        task["data_source_label"],
        task["experiment_mode"],
        task["augmentation_ratio"],
        payload["attack_types_combined"],
        task["feature_set"],
        task["classifier_name"],
        task["hyperparameters_enabled"],
    )


@pytest.mark.parametrize("mode", ["combined_files", "separate_files"])
def test_actual_sequential_plan_dispatch_and_canonical_ids(runtime, mode, tmp_path):
    file = str(tmp_path / ("data" if mode == "combined_files" else "data.csv"))
    plan, metadata, ids, tasks = make_plan(runtime, file, mode)
    payload = make_payload(file, mode)
    cache = {
        cache_key(runtime, tasks[0], payload): result_row(runtime, tasks[0], payload, 0.5, 0.99),
        cache_key(runtime, tasks[2], payload): result_row(runtime, tasks[2], payload, 0.9, 0.9),
        "foreign-run": result_row(runtime, tasks[1], payload, 1, 1, experiment_run=RUN - 1),
    }
    original_cache = copy.deepcopy(cache)
    result = runtime.order_sequential_tasks_by_metrics(
        plan,
        metadata,
        100,
        cache,
        payload,
        {"global_ids": ids, "canonical_total": 30},
    )
    assert [item[3] for item in result] == ["B", "A", "C"]
    assert set(result) == set(plan)
    assert ids == {item: index for index, item in enumerate(plan, 10)}
    assert cache == original_cache
    # Verify the exact downstream model filter uses the scheduled order.
    base_models = {name: object() for name in ("A", "C", "B")}
    group, _, names = filter_models_for_plan_group(base_models, result, FEATURE, False, 0.25)
    assert list(group) == names == ["B", "A", "C"]
    assert list(pending_metric_order.preserve_model_order(base_models, group)) == list(base_models)


def test_actual_partition_keeps_cached_slots_and_worker_positions(runtime, tmp_path):
    file = str(tmp_path / "dataset")
    plan, metadata, ids, tasks = make_plan(runtime, file, ratio=None)
    payload = make_payload(file)
    # Original rows can be reused; other-ratio rows are only ranking evidence.
    other_tasks = runtime.build_feature_process_plan(
        [(FEATURE, False, 0.5, "A"), (FEATURE, False, 0.5, "B")],
        metadata,
        100,
        file,
        "combined_files",
        RUN,
    )
    cache = {
        cache_key(runtime, tasks[1], payload): result_row(runtime, tasks[1], payload, 1, 1),
        cache_key(runtime, other_tasks[0], payload): result_row(runtime, other_tasks[0], payload, 0.6, 0.9),
        cache_key(runtime, other_tasks[1], payload): result_row(runtime, other_tasks[1], payload, 0.9, 0.9),
    }
    cached, pending = runtime.partition_feature_process_tasks(tasks, cache, payload, {})
    assert list(cached) == [ids[plan[1]]]
    assert [item["classifier_name"] for item in pending[FEATURE]] == ["B", "A"]
    assert [item["pending_queue_position"] for item in pending[FEATURE]] == [1, 2]
    assert {item["global_id"] for item in pending[FEATURE]} == {ids[plan[0]], ids[plan[2]]}
    assert all(item["pending_queue_total"] == 2 for item in pending[FEATURE])
    ordered = runtime.order_sequential_tasks_by_metrics(
        plan,
        metadata,
        100,
        cache,
        payload,
        {"global_ids": ids, "canonical_total": 30},
    )
    assert [item[3] for item in ordered] == ["B", "Recovered", "A"]


def test_actual_disabled_and_legacy_elapsed_policy(runtime, tmp_path):
    file = str(tmp_path / "dataset")
    _, _, _, tasks = make_plan(runtime, file)
    payload = make_payload(file, config=make_config(False))
    cache = {
        cache_key(runtime, tasks[0], payload): result_row(runtime, tasks[0], payload, 0.1, 0.1, elapsed_time_s=50),
        cache_key(runtime, tasks[2], payload): result_row(runtime, tasks[2], payload, 0.9, 0.9, elapsed_time_s=10),
    }
    queues = {FEATURE: tasks.copy()}
    runtime.sort_pending_feature_process_tasks(queues, cache, payload)
    assert queues[FEATURE] == tasks
    payload["config"]["stacking"]["sort_pending_by_elapsed_time"] = True
    runtime.sort_pending_feature_process_tasks(queues, cache, payload)
    assert [item["classifier_name"] for item in queues[FEATURE]] == ["B", "A", "C"]


@pytest.mark.parametrize("combined", [True, False])
def test_outer_orchestrators_finish_each_run_before_next(combined):
    runtime = source_runtime()
    runtime.BackgroundColors = SimpleNamespace(BOLD="", CYAN="")
    runtime.Style = SimpleNamespace(RESET_ALL="")
    runtime.sequential_combined_reuse_enabled = lambda _: False
    events = []

    def complete_run(*_args, config, **_kwargs):
        run = runtime.get_current_experiment_run(config)
        assert pending_sort.resolve_policy(config).enabled
        events.extend([(run, "start"), (run, "complete")])

    runtime.process_combined_files_evaluation = complete_run
    runtime.orchestrate_all_combinations = complete_run
    config = {"stacking": {"pending_sort": {"enabled": True}, "experiment_runs": 5}}
    if combined:
        combined_orchestration.process_combined_files_evaluation(
            [], [None], ATTACKS, "data", config=config, _runtime=runtime
        )
    else:
        combined_orchestration.orchestrate_all_combinations("data", config=config, _runtime=runtime)
    assert events == [(run, event) for run in range(1, 6) for event in ("start", "complete")]
    assert "experiment_run" not in config["stacking"]


def test_live_cli_and_yaml_merge(monkeypatch):
    stacking = pytest.importorskip("stacking", reason="Full stacking runtime dependencies are required")
    monkeypatch.setattr(sys, "argv", ["stacking.py", "--sort-pending-by-metrics", "--experiment-runs", "5"])
    args = stacking.parse_cli_args()
    config = stacking.merge_configs(stacking.get_default_config(), {}, args)
    assert pending_sort.resolve_policy(config).enabled
    assert config["stacking"]["experiment_runs"] == 5
    yaml_config = {"stacking": {"pending_sort": {"enabled": True, "criteria": [{"accuracy": "desc"}]}}}
    config = stacking.merge_configs(stacking.get_default_config(), yaml_config, None)
    assert pending_sort.resolve_policy(config).criteria == (("accuracy", "desc"),)


def test_independent_seeded_estimators_keep_predictions_when_reordered():
    """Ordering independent seeded fits must not change their per-model predictions."""
    from sklearn.base import clone
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split

    x, y = make_classification(n_samples=120, n_features=6, random_state=17)
    x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=19, stratify=y)
    models = {
        "RF": RandomForestClassifier(n_estimators=5, random_state=23, n_jobs=1),
        "LR": LogisticRegression(random_state=23),
    }

    def evaluate(order):
        output = {}
        for name in order:
            predicted = clone(models[name]).fit(x_train, y_train).predict(x_test)
            output[name] = (
                predicted.tolist(),
                f1_score(y_test, predicted, average="weighted"),
                accuracy_score(y_test, predicted),
            )
        return output

    assert evaluate(["RF", "LR"]) == evaluate(["LR", "RF"])
