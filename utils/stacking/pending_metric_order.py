"""Rank pending classifier tasks using a run-local, read-only cache snapshot.

The existing runtime identity builders own dataset/attack/HP normalization.
Ranking is advisory only: it cannot make any cache entry eligible for reuse.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from numbers import Real
from typing import Any

from utils.stacking.pending_sort import PendingSortPolicy

Task = dict[str, Any]
IdentityBuilder = Callable[[dict, dict, bool], tuple | None]
TaskIdentityBuilder = Callable[[dict, dict, bool], tuple]
RunParser = Callable[[Any], int]
ORIGINAL = "original_only"
AUGMENTED = "original_training_augmented_training"
IDENTITY_FIELDS = {
    "dataset",
    "execution_mode",
    "data_source",
    "experiment_mode",
    "augmentation_ratio",
    "attack_types_combined",
    "hyperparameters_enabled",
    "feature_set",
    "model_name",
    "experiment_run",
}


@dataclass(frozen=True)
class ComparableIdentity:
    """Normalized production runtime identity, excluding sample shape."""

    dataset: str
    execution_mode: str
    data_source: str
    experiment_mode: str
    ratio: str
    attack_scope: str
    hyperparameter_mode: str
    feature_set: str
    classifier: str

    def scope(self) -> tuple[str, ...]:
        """Match a classifier, dataset, attack scope, feature and HP mode."""
        return (
            self.dataset,
            self.execution_mode,
            self.attack_scope,
            self.hyperparameter_mode,
            self.feature_set,
            self.classifier,
        )

    def supported(self) -> bool:
        """Exclude old synthetic-test modes and inconsistent source labels."""
        if self.execution_mode not in ("combined_files", "separate_files") or not self.dataset:
            return False
        combined = self.execution_mode == "combined_files"
        if self.experiment_mode == ORIGINAL:
            return self.ratio == "0.0" and self.data_source == ("Original Combined Files" if combined else "Original")
        if self.experiment_mode != AUGMENTED:
            return False
        ratio = finite_number(self.ratio)
        if ratio is None or ratio <= 0:
            return False
        scaled_ratio = ratio * 100
        if not math.isfinite(scaled_ratio):
            return False
        suffix = "_CombinedFiles" if combined else ""
        return self.data_source == f"TrainingAugmented@{int(scaled_ratio)}%{suffix}"


def finite_number(value: Any) -> float | None:
    """Reject missing, boolean, nonnumeric and nonfinite scalars."""
    if isinstance(value, bool) or not isinstance(value, (str, Real)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def quality_score(value: Any) -> float | None:
    """Accept only unrounded quality scores in the repository's [0, 1] domain."""
    number = finite_number(value)
    return number if number is not None and 0 <= number <= 1 else None


def positive_count(value: Any) -> int | None:
    """Accept positive integral sample and feature counts."""
    number = finite_number(value)
    return int(number) if number is not None and number > 0 and number.is_integer() else None


@dataclass(frozen=True)
class Evidence:
    """One actual cached result, never independently maximized metrics."""

    identity: ComparableIdentity
    features: tuple[str, ...]
    train_count: int
    test_count: int
    f1: float | None
    accuracy: float | None
    elapsed: float | None

    def value(self, name: str) -> float | None:
        """Return the selected metric from the same result row."""
        return {"weighted_f1_score": self.f1, "accuracy": self.accuracy, "elapsed_time_s": self.elapsed}[name]


def evidence_key(evidence: Evidence, policy: PendingSortPolicy) -> tuple:
    """Lexicographic order, with missing values last for every criterion."""
    key = []
    for name, direction in policy.criteria:
        value = evidence.value(name)
        key.append((1, 0.0) if value is None else (0, -value if direction == "desc" else value))
    return tuple(key)


def build_evidence_index(
    cache: Mapping,
    payload: dict,
    run: int,
    policy: PendingSortPolicy,
    *,
    result_identity: IdentityBuilder,
    parse_run: RunParser,
) -> dict[tuple, list[Evidence]]:
    """Index eligible rows once; missing or foreign run metadata is rejected."""
    index = defaultdict(list)
    for row in cache.values():
        if not isinstance(row, dict) or not IDENTITY_FIELDS.issubset(row):
            continue
        try:
            if parse_run(row.get("experiment_run")) != run:
                continue
            raw_identity = result_identity(row, payload, True)
            if raw_identity is None or len(raw_identity) != 13:
                continue
            identity = ComparableIdentity(*raw_identity[:9])
            if not identity.supported():
                continue
            feature_count = positive_count(row.get("n_features"))
            train_count = positive_count(row.get("n_samples_train"))
            test_count = positive_count(row.get("n_samples_test"))
            features = raw_identity[12]
            if not isinstance(features, tuple) or len(features) != feature_count or not train_count or not test_count:
                continue
            elapsed = finite_number(row.get("elapsed_time_s"))
            evidence = Evidence(
                identity,
                features,
                train_count,
                test_count,
                quality_score(row.get("weighted_f1_score")),
                quality_score(row.get("accuracy")),
                elapsed if elapsed is not None and elapsed > 0 else None,
            )
            # A missing primary quality metric cannot provide a valid priority.
            if evidence.value(policy.criteria[0][0]) is not None:
                index[identity.scope()].append(evidence)
        except (TypeError, ValueError, OverflowError, IndexError, KeyError):
            # Invalid metadata is not a reason to abort or rerun a valid task.
            continue
    return dict(index)


def select_evidence(
    task: Task,
    identity: ComparableIdentity,
    index: Mapping[tuple, Sequence[Evidence]],
    policy: PendingSortPolicy,
    *,
    is_lstm: Callable[[str], bool],
) -> tuple[Evidence | None, str]:
    """Prefer exact ratio, same training mode, then the other supported mode.

    The best complete row within a tier is selected by the configured criteria.
    A different feature/HP scope or held-out population is never a fallback.
    """
    if not identity.supported():
        return None, "missing"
    names = tuple(str(name) for name in task["expected_feature_names"])
    test_count = task.get("expected_n_samples_test")
    train_count = task.get("expected_n_samples_train")
    lstm = is_lstm(identity.classifier)
    best = None
    best_key = None
    best_source = "missing"
    for row in index.get(identity.scope(), ()):
        if row.features != names or len(names) != task["expected_n_features"]:
            continue
        if not lstm and (test_count is None or row.test_count != test_count):
            continue
        if row.identity == identity:
            if not lstm and train_count is not None and row.train_count != train_count:
                continue
            tier, source = 0, "exact"
        elif row.identity.experiment_mode == identity.experiment_mode:
            tier, source = 1, "same_training_mode"
        else:
            tier, source = 2, "other_training_mode"
        # Deterministic even when a cache mapping was reconstructed in a different order.
        key = (tier, evidence_key(row, policy), row.identity.ratio, row.identity.data_source)
        if best_key is None or key < best_key:
            best, best_key, best_source = row, key, source
    return best, best_source


def group_key(task: Task) -> tuple:
    """Preserve the scheduler's phase, feature and HP ownership boundaries."""
    return (
        task["experiment_run"],
        task["execution_mode"],
        task["dataset"],
        task["feature_set"],
        task["data_source_label"],
        task["experiment_mode"],
        task["augmentation_ratio"],
        task["hyperparameters_enabled"],
    )


def sort_pending_queues(
    queues: dict,
    cache: Mapping,
    payload: dict,
    run: int,
    policy: PendingSortPolicy,
    *,
    task_identity: TaskIdentityBuilder,
    result_identity: IdentityBuilder,
    parse_run: RunParser,
    is_lstm: Callable[[str], bool],
    log: Callable[[str], None] = print,
) -> None:
    """Sort only contiguous comparable pending groups, preserving task objects.

    A worker's queue is still feature-owned. This does not promise a global
    launch or finish order between independent workers.
    """
    if not policy.enabled:
        return
    for tasks in queues.values():
        if any(parse_run(task.get("experiment_run")) != run for task in tasks):
            raise ValueError("Pending metric sorting received tasks outside the active experiment run")
    index = build_evidence_index(cache, payload, run, policy, result_identity=result_identity, parse_run=parse_run)
    estimated = missing = 0
    for queue_name, tasks in queues.items():
        reordered: list[Task] = []
        for _, group in groupby(tasks, key=group_key):
            ranked = []
            for task in group:
                raw_identity = task_identity(task, payload, False)
                identity = ComparableIdentity(*raw_identity)
                evidence, source = select_evidence(task, identity, index, policy, is_lstm=is_lstm)
                # Stacking must remain last regardless of its quality metrics.
                key = (
                    task["classifier_name"] == "StackingClassifier",
                    evidence is None,
                    evidence_key(evidence, policy) if evidence is not None else (),
                )
                ranked.append((key, task, evidence, source))
                estimated += evidence is not None
                missing += evidence is None
            ranked.sort(key=lambda item: item[0])  # Stable ties retain canonical order.
            reordered.extend(item[1] for item in ranked)
            if ranked:
                first = ranked[0][1]
                entries = []
                for _, task, evidence, source in ranked:
                    details = "missing"
                    if evidence is not None:
                        details = (
                            f"F1={evidence.f1}, ACC={evidence.accuracy}, "
                            f"elapsed={evidence.elapsed}, {source}, evidence_ratio={evidence.identity.ratio}"
                        )
                    entries.append(f"{task['classifier_name']} (ID={task['global_id']}; {details})")
                log(
                    f"[PENDING METRIC SORT] Run={run} | Feature={first['feature_set']} | "
                    f"HP={first['hyperparameters_enabled']} | Ratio={first['augmentation_ratio']} | "
                    + " -> ".join(entries)
                )
        queues[queue_name] = reordered
    criteria = ", ".join(f"{name}:{direction}" for name, direction in policy.criteria)
    log(
        f"[PENDING METRIC SORT] Run={run} | Scope=current_run | Criteria={criteria} | "
        f"With evidence={estimated} | Without evidence={missing} | Snapshot=run startup"
    )


def reorder_sequential_plan(
    plan: list[tuple],
    metadata: Mapping,
    sample_count: int,
    cache: dict,
    payload: dict,
    run: int,
    global_ids: dict,
    canonical_total: int,
    *,
    build_plan: Callable,
    cache_result: Callable,
    sort_queues: Callable,
    log: Callable[[str], None] = print,
) -> list[tuple]:
    """Rank only cache-miss slots in the sequential plan; retain all identities.

    Explicit/custom feature modes without the production compact descriptor
    stay in their canonical slots instead of guessing their schema.
    """
    supported = [(position, item) for position, item in enumerate(plan) if item[0] in metadata]
    unsupported = sorted({item[0] for item in plan if item[0] not in metadata})
    if unsupported:
        log(f"[PENDING METRIC SORT] Run={run} | No compact metadata for {unsupported}; retaining canonical order")
    if not supported:
        return list(plan)
    tasks = build_plan(
        [item for _, item in supported],
        metadata,
        sample_count,
        payload["file"],
        payload["execution_mode"],
        run,
        global_ids,
        canonical_total,
    )
    positions = []
    pending = []
    for (position, _), task in zip(supported, tasks, strict=True):
        if cache_result(task, cache, payload["attack_types_combined"]) is None:
            positions.append(position)
            pending.append(task)
    queues = {"sequential": pending}
    sort_queues(queues, cache, payload)
    result = list(plan)
    for position, task in zip(positions, queues["sequential"], strict=True):
        result[position] = (
            task["feature_set"],
            task["hyperparameters_enabled"],
            task["augmentation_ratio"],
            task["classifier_name"],
        )
    return result


def preserve_model_order(base_models: Mapping, group_models: Mapping) -> dict:
    """Keep ensemble estimator order canonical while individual dispatch is ranked."""
    return {name: group_models[name] for name in base_models if name in group_models}
