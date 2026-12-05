"""Run-local ranking, cache evidence compatibility and stable queue contracts."""

from typing import Any

import copy
import json
import math
from functools import partial

import pytest

from utils.stacking import pending_metric_order as ordering
from utils.stacking import pending_sort, runtime_planning

RUN = 2
FILE = "Datasets/Example/"
FEATURE = "Full Features"
ATTACKS = ["BENIGN", "Attack"]
PAYLOAD = {"file": FILE, "execution_mode": "combined_files", "attack_types_combined": ATTACKS}
POLICY = pending_sort.PendingSortPolicy(True)


def task(name, global_id, ratio=0.25, *, run=RUN, feature=FEATURE, hp=False, mode="combined_files"):
    """Build a matrix-free descriptor through the actual production plan builder."""
    return runtime_planning.build_feature_process_plan(
        [(feature, hp, ratio, name)],
        {feature: {"feature_names": ["a", "b"], "feature_count": 2}},
        100,
        FILE,
        mode,
        run,
        {(feature, hp, ratio, name): global_id},
        100,
        generate_experiment_id=lambda *_: "experiment",
        math=math,
        resolve_feature_set_worker_key=lambda _: "feature",
        validate_experiment_runs=lambda value, _: value,
    )[0]


def row(item, f1, acc, elapsed=100.0, **overrides):
    """Represent the normalized rows returned by production cache deserialization."""
    data = {
        "dataset": item["dataset"],
        "model_name": item["classifier_name"],
        "feature_set": item["feature_set"],
        "execution_mode": item["execution_mode"],
        "data_source": item["data_source_label"],
        "experiment_mode": item["experiment_mode"],
        "augmentation_ratio": item["augmentation_ratio"],
        "hyperparameters_enabled": item["hyperparameters_enabled"],
        "attack_types_combined": ATTACKS,
        "experiment_run": item["experiment_run"],
        "n_features": 2,
        "features_list": ["a", "b"],
        "n_samples_train": 80 if item["augmentation_ratio"] is None else 100,
        "n_samples_test": 20,
        "weighted_f1_score": f1,
        "accuracy": acc,
        "elapsed_time_s": elapsed,
    }
    data.update(overrides)
    return data


def identity(dataset, mode, source, training, ratio, attacks, hp, feature, name):
    """Test double for the production normalized identity tuple contract."""
    return (
        dataset,
        mode,
        source,
        training,
        "0.0" if training == "original_only" else str(float(ratio)),
        json.dumps(sorted(attacks)) if attacks else "None",
        "optimized" if hp else "default",
        feature,
        name,
    )


def task_identity(item, payload, include_shape):
    key = identity(
        payload["file"],
        item["execution_mode"],
        item["data_source_label"],
        item["experiment_mode"],
        item["augmentation_ratio"],
        payload["attack_types_combined"],
        item["hyperparameters_enabled"],
        item["feature_set"],
        item["classifier_name"],
    )
    if include_shape:
        return key + (
            item["expected_n_features"],
            item["expected_n_samples_train"],
            item["expected_n_samples_test"],
            tuple(item["expected_feature_names"]),
        )
    return key


def result_identity(item, _payload, include_shape):
    key = identity(
        item["dataset"],
        item["execution_mode"],
        item["data_source"],
        item["experiment_mode"],
        item["augmentation_ratio"],
        item["attack_types_combined"],
        item["hyperparameters_enabled"],
        item["feature_set"],
        item["model_name"],
    )
    if include_shape:
        return key + (item["n_features"], item["n_samples_train"], item["n_samples_test"], tuple(item["features_list"]))
    return key


def parse_run(value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("invalid run")
    return value


def sort(queues, cache, policy=POLICY, run=RUN, log=lambda _: None):
    ordering.sort_pending_queues(
        queues,
        cache,
        PAYLOAD,
        run,
        policy,
        task_identity=task_identity,
        result_identity=result_identity,
        parse_run=parse_run,
        is_lstm=lambda name: name == "LSTM",
        log=log,
    )


def names(queue):
    return [item["classifier_name"] for item in queue]


def cache_rows(*rows):
    return dict(enumerate(rows))


@pytest.mark.parametrize(
    "choice,expected",
    [
        ("f1", ["FastTie", "HighAccTie", "HighestAcc", "Unknown"]),
        ("accuracy", ["HighestAcc", "HighAccTie", "FastTie", "Unknown"]),
        ("metrics", ["HighAccTie", "FastTie", "HighestAcc", "Unknown"]),
    ],
)
def test_three_modes_and_secondary_criteria(choice, expected):
    tasks = [task(name, i) for i, name in enumerate(["Unknown", "HighestAcc", "FastTie", "HighAccTie"], 1)]
    cache = cache_rows(row(tasks[1], 0.8, 0.99, 10), row(tasks[2], 0.9, 0.85, 20), row(tasks[3], 0.9, 0.9, 100))
    before = copy.deepcopy(cache)
    queue = {FEATURE: tasks.copy()}
    sort(queue, cache, pending_sort.PendingSortPolicy(True, pending_sort.CLI_CRITERIA[choice]))
    assert names(queue[FEATURE]) == expected
    assert cache == before
    assert {id(item) for item in queue[FEATURE]} == {id(item) for item in tasks}


def test_exact_evidence_preferred_over_better_other_ratios():
    a, b = task("A", 1), task("B", 2)
    cache = cache_rows(row(a, 0.6, 0.8), row(task("A", 3, 0.5), 0.99, 0.99), row(b, 0.7, 0.8))
    queues = {FEATURE: [a, b]}
    sort(queues, cache)
    assert names(queues[FEATURE]) == ["B", "A"]


def test_fallback_same_training_mode_precedes_baseline():
    a, b, c = task("A", 1), task("B", 2), task("C", 3)
    cache = cache_rows(
        row(task("A", 4, 0.5), 0.8, 0.85),
        row(task("A", 5, None), 0.99, 0.99),
        row(task("B", 6, None), 0.9, 0.9),
        row(c, 0.7, 0.8),
    )
    queues = {FEATURE: [a, b, c]}
    messages: list[Any] = []
    sort(queues, cache, log=messages.append)
    assert names(queues[FEATURE]) == ["B", "A", "C"]
    assert any("same_training_mode" in message and "other_training_mode" in message for message in messages)


def test_no_cross_run_dataset_hp_feature_attack_or_legacy_evidence():
    a, b = task("A", 1), task("B", 2)
    foreign = [
        row(a, 0.99, 0.99, experiment_run=1),
        row(a, 0.99, 0.99, experiment_run=3),
        row(a, 0.99, 0.99, experiment_run=None),
        row(a, 0.99, 0.99, dataset="another dataset"),
        row(a, 0.99, 0.99, feature_set="GA Features"),
        row(a, 0.99, 0.99, hyperparameters_enabled=True),
        row(a, 0.99, 0.99, attack_types_combined=["AnotherAttack"]),
        row(a, 0.99, 0.99, execution_mode="separate_files"),
        row(a, 0.99, 0.99, features_list=["b", "a"]),
        row(a, 0.99, 0.99, n_samples_test=21),
        row(a, 0.99, 0.99, experiment_mode="original_training_augmented_testing"),
        row(a, 0.99, 0.99, data_source="Augmented@25%_CombinedFiles"),
    ]
    queues = {FEATURE: [a, b]}
    sort(queues, cache_rows(*foreign, row(b, 0.1, 0.2)))
    assert names(queues[FEATURE]) == ["B", "A"]


@pytest.mark.parametrize("value", [None, True, "bad", -0.1, 1.01, float("nan"), float("inf"), [0.8]])
def test_invalid_primary_metric_is_missing(value):
    a, b = task("A", 1), task("B", 2)
    queues = {FEATURE: [a, b]}
    sort(queues, cache_rows(row(a, value, 1, 1), row(b, 0, 0, 50)))
    assert names(queues[FEATURE]) == ["B", "A"]


def test_secondary_missing_and_elapsed_ties_are_deterministic():
    items = [task(name, i) for i, name in enumerate(["Missing", "Slow", "Fast1", "Fast2", "NoTime"], 1)]
    cache = cache_rows(
        row(items[0], 0.9, None, 1),
        row(items[1], 0.9, 0.8, 50),
        row(items[2], 0.9, 0.8, 5),
        row(items[3], 0.9, 0.8, 5),
        row(items[4], 0.9, 0.8, 0),
    )
    queues = {FEATURE: items.copy()}
    sort(queues, cache)
    assert names(queues[FEATURE]) == ["Fast1", "Fast2", "Slow", "NoTime", "Missing"]


def test_metrics_are_from_one_row_not_independent_maxima():
    a, b = task("A", 1), task("B", 2)
    cache = cache_rows(
        row(task("A", 3, 0.5), 0.9, 0.6), row(task("A", 4, 0.75), 0.8, 1), row(task("B", 5, 0.5), 0.9, 0.8)
    )
    queues = {FEATURE: [a, b]}
    sort(queues, cache)
    assert names(queues[FEATURE]) == ["B", "A"]


def test_run_mismatch_rejected_before_mutation_and_disabled_is_noop():
    items = [task("A", 1), task("B", 2, run=RUN + 1)]
    queues = {FEATURE: items.copy()}
    with pytest.raises(ValueError, match="outside the active experiment run"):
        sort(queues, {})
    assert queues[FEATURE] == items
    sort(queues, {}, pending_sort.PendingSortPolicy())
    assert queues[FEATURE] == items


def test_feature_and_phase_boundaries_and_ensemble_preserved():
    items = [
        task("A", 1, None),
        task("B", 2, None),
        task("StackingClassifier", 3, None),
        task("A", 4),
        task("B", 5),
        task("StackingClassifier", 6),
    ]
    pca = [task("A", 7, feature="PCA Components"), task("B", 8, feature="PCA Components")]
    cache = cache_rows(
        *(
            row(item, score, score)
            for item, score in zip(items + pca, [0.1, 0.2, 1, 0.3, 0.4, 1, 0.9, 0.1], strict=True)
        )
    )
    queues = {FEATURE: items.copy(), "PCA Components": pca.copy()}
    sort(queues, cache)
    assert [item["global_id"] for item in queues[FEATURE]] == [2, 1, 3, 5, 4, 6]
    assert [item["global_id"] for item in queues["PCA Components"]] == [7, 8]


def test_sequential_plan_keeps_cache_hit_and_unsupported_slots():
    plan = [(FEATURE, False, None, name) for name in ("A", "Recovered", "B", "StackingClassifier")]
    plan += [("Explicit Features", False, None, name) for name in ("A", "B")]
    metadata = {FEATURE: {"feature_names": ["a", "b"], "feature_count": 2}}
    ids = {item: i for i, item in enumerate(plan, 1)}
    cache = cache_rows(row(task("A", 1, None), 0.1, 0.1), row(task("B", 3, None), 0.9, 0.9))
    build_plan = partial(
        runtime_planning.build_feature_process_plan,
        generate_experiment_id=lambda *_: "experiment",
        math=math,
        resolve_feature_set_worker_key=lambda _: "full",
        validate_experiment_runs=lambda v, _: v,
    )
    messages: list[Any] = []
    result = ordering.reorder_sequential_plan(
        plan,
        metadata,
        100,
        cache,
        PAYLOAD,
        RUN,
        ids,
        len(plan),
        build_plan=build_plan,
        cache_result=lambda item, *_: {} if item["classifier_name"] == "Recovered" else None,
        sort_queues=lambda queues, snapshot, _: sort(queues, snapshot),
        log=messages.append,
    )
    assert [item[3] for item in result] == ["B", "Recovered", "A", "StackingClassifier", "A", "B"]
    assert set(result) == set(plan)
    assert "Explicit Features" in messages[0]
    models = {name: object() for name in ("A", "B", "Recovered")}
    reordered = {name: models[name] for name in ("B", "Recovered", "A")}
    assert list(ordering.preserve_model_order(models, reordered)) == list(models)


def test_empty_cache_preserves_canonical_order():
    items = [task("B", 1), task("A", 2), task("StackingClassifier", 3)]
    queues = {FEATURE: items.copy()}
    sort(queues, {})
    assert queues[FEATURE] == items


def test_missing_identity_fields_cannot_be_inferred_for_ranking():
    a, b = task("A", 1), task("B", 2)
    incomplete = row(a, 1, 1)
    del incomplete["execution_mode"]
    queues = {FEATURE: [a, b]}
    sort(queues, cache_rows(incomplete, row(b, 0.5, 0.5)))
    assert names(queues[FEATURE]) == ["B", "A"]
