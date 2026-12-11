"""Descriptive, matched comparisons of validated stacking cache observations."""

from collections import defaultdict
from itertools import combinations
import json
from typing import Any, TypedDict

from utils.stacking.statistics_provenance import cohort, observation_variant

from utils.stacking.statistics_summary import AGGREGATED_METRICS, calculate_metric_statistics, finite_number

METRICS = tuple(metric[0] for metric in AGGREGATED_METRICS)
DIRECTIONS = {metric[0]: metric[2] for metric in AGGREGATED_METRICS}
DIMENSIONS = ("Augmentation", "Augmentation_Ratios", "Hyperparameters", "Feature_Selection", "Classifiers")
ORIGINAL = "original_only"
AUGMENTED = "original_training_augmented_training"


def text(value: Any) -> str:
    """Normalize missing scalar metadata without converting it into evidence."""
    if value is None or str(value).strip().lower() in {"", "nan", "none", "<na>", "nat"}:
        return ""
    return str(value).strip()


def metric_value(row: dict, metric: str) -> float | None:
    """Return a finite, domain-valid persisted observation; never impute values."""
    raw = row.get(metric)
    if isinstance(raw, bool):
        return None
    value = finite_number(raw)
    if value is None or value < 0 or (not metric.endswith("_s") and value > 1):
        return None
    return value


def observations(groups: dict) -> list[dict]:
    """Flatten a production-deduplicated family/identity/run snapshot."""
    rows = []
    for key, group in groups.items():
        family, identity = key[:2]
        for run, row in sorted(group["run_rows"].items()):
            clean = dict(row)
            clean.update(cache_family=family, experiment_run=run, cache_identity=json.dumps(identity))
            rows.append(clean)
    return sorted(rows, key=lambda row: (row["cache_family"], row["experiment_run"], row["cache_identity"]))


def context(row: dict) -> tuple[str, ...] | None:
    """Require a dataset, execution mode, evaluation method and test count for pairing."""
    fields = ("cache_family", "dataset", "execution_mode", "cv_method", "n_samples_test")
    values = tuple(text(row.get(field)) for field in fields)
    test_count = finite_number(row.get("n_samples_test"))
    if not all(values) or test_count is None or test_count <= 0 or not test_count.is_integer():
        return None
    identity = json.loads(row["cache_identity"])
    return (*values[:-1], str(int(test_count)), identity[4])


def factors(row: dict) -> dict[str, tuple[str, ...]]:
    """Derive controlled factor labels from the canonical resume identity."""
    _, source, experiment, ratio, _, hp, feature, classifier = json.loads(row["cache_identity"])
    return {
        "augmentation": (experiment, source, ratio),
        "hp": (hp,),
        "feature": (feature,),
        "classifier": (classifier, text(row.get("classifier_type")), text(row.get("model"))),
    }


class _RepeatedGroup(TypedDict):
    """Preserve observations under their exact persisted run numbers."""

    representative: dict
    runs: set[int]
    run_rows: dict[int, dict]


def repeated_groups(rows: list[dict]) -> dict:
    """Partition resume identities by persisted evaluation context before cross-run aggregation."""
    grouped: dict[tuple, _RepeatedGroup] = {}
    for row in rows:
        run = row["experiment_run"]
        scope = context(row)
        # Unknown evaluation context is not evidence of cross-run equivalence.
        key = (
            row["cache_family"],
            row["cache_identity"],
            scope if scope is not None else ("unknown", run),
            text(row.get("model")),
            text(row.get("classifier_type")),
            observation_variant(row),
        )
        group = grouped.setdefault(key, {"representative": row, "runs": set(), "run_rows": {}})
        group["runs"].add(run)
        group["run_rows"][run] = row
    return grouped


def run_deltas(groups: dict) -> list[dict]:
    """Compare actual earlier/later observations of the same evaluation configuration."""
    output = []
    for group in groups.values():
        for (first, before), (second, after) in combinations(sorted(group["run_rows"].items()), 2):
            row = {
                key: before.get(key)
                for key in (
                    "cache_family",
                    "dataset",
                    "cache_identity",
                    "model",
                    "classifier_type",
                    "cv_method",
                    "n_samples_test",
                )
            }
            row.update(baseline_run=first, experiment_run=second, scientific_context=observation_variant(before))
            for metric in METRICS:
                left, right = metric_value(before, metric), metric_value(after, metric)
                row[f"baseline_{metric}"] = left
                row[f"candidate_{metric}"] = right
                row[f"delta_{metric}"] = None if left is None or right is None else right - left
            output.append(row)
    return output


def factor_key(row: dict, dimension: str) -> tuple | None:
    """Match within a run, holding non-target design factors fixed."""
    scope = context(row)
    if scope is None:
        return None
    scientific = cohort(row, dimension)
    if scientific:
        scope = (*scope, scientific)
    values = factors(row)
    experiment, source, ratio = values["augmentation"]
    if not all(values[key][0] for key in values):
        return None
    if dimension in {"Augmentation", "Augmentation_Ratios"}:
        # Historical synthetic-test modes are not comparable to original held-out tests.
        if experiment not in {ORIGINAL, AUGMENTED}:
            return None
        number = finite_number(ratio)
        if number is None or (experiment == ORIGINAL and number != 0) or (experiment == AUGMENTED and number <= 0):
            return None
        combined = row["execution_mode"] == "combined_files"
        if experiment == ORIGINAL:
            expected_source = "Original Combined Files" if combined else "Original"
        else:
            scaled = number * 100
            if not finite_number(scaled):
                return None
            expected_source = f"TrainingAugmented@{int(scaled)}%" + ("_CombinedFiles" if combined else "")
        if source != expected_source:
            return None
        if dimension == "Augmentation_Ratios" and experiment != AUGMENTED:
            return None
        omitted = "augmentation"
    else:
        omitted = {"Hyperparameters": "hp", "Feature_Selection": "feature", "Classifiers": "classifier"}[dimension]
    return (row["experiment_run"], *scope, *(value for key, value in values.items() if key != omitted))


def level(row: dict, dimension: str) -> str:
    """Return a deterministic contrast label."""
    values = factors(row)
    if dimension in {"Augmentation", "Augmentation_Ratios"}:
        experiment, _, ratio = values["augmentation"]
        return "Original" if experiment == ORIGINAL else f"Augmented {float(ratio)}"
    key = {"Hyperparameters": "hp", "Feature_Selection": "feature", "Classifiers": "classifier"}[dimension]
    return " / ".join(item for item in values[key] if item)


def ordered_pair(left: dict, right: dict, dimension: str) -> tuple[dict, dict] | None:
    """Orient baseline-to-candidate; reject equal levels and invalid contrasts."""
    if level(left, dimension) == level(right, dimension):
        return None
    if dimension in {"Augmentation", "Augmentation_Ratios"}:
        left, right = sorted((left, right), key=lambda row: float(factors(row)["augmentation"][2]))
        if dimension == "Augmentation" and factors(left)["augmentation"][0] != ORIGINAL:
            return None
    elif dimension == "Hyperparameters":
        left, right = sorted((left, right), key=lambda row: factors(row)["hp"])
        if (factors(left)["hp"], factors(right)["hp"]) != (("default",), ("optimized",)):
            return None
    else:
        left, right = sorted((left, right), key=lambda row: level(row, dimension))
        if dimension == "Feature_Selection" and level(right, dimension) == "Full Features":
            left, right = right, left
    return left, right


def matched_pairs(rows: list[dict], dimension: str) -> list[dict]:
    """Enumerate actual same-run comparisons, not a Cartesian grid of missing tasks."""
    groups = defaultdict(list)
    for row in rows:
        key = factor_key(row, dimension)
        if key is not None:
            groups[key].append(row)
    pairs = []
    for key, members in groups.items():
        for first, second in combinations(members, 2):
            pair = ordered_pair(first, second, dimension)
            if pair is None:
                continue
            left, right = pair
            output = dict(
                zip(
                    (
                        "experiment_run",
                        "cache_family",
                        "dataset",
                        "execution_mode",
                        "cv_method",
                        "n_samples_test",
                        "attack_scope",
                    ),
                    key[:7],
                )
            )
            output.update(
                baseline=level(left, dimension),
                candidate=level(right, dimension),
                baseline_identity=left["cache_identity"],
                candidate_identity=right["cache_identity"],
                baseline_scientific_context=observation_variant(left),
                candidate_scientific_context=observation_variant(right),
            )
            for name in (
                "feature_set",
                "model_name",
                "hyperparameter_mode",
                "experiment_mode",
                "augmentation_ratio",
                "n_samples_train",
                "n_features",
                "features_list",
                "hyperparameters",
                "Hardware",
            ):
                output[f"baseline_{name}"] = left.get(name)
                output[f"candidate_{name}"] = right.get(name)
            for field in ("features_list", "hyperparameters", "n_samples_train", "Hardware"):
                before_text, after_text = text(left.get(field)), text(right.get(field))
                output[f"same_{field}"] = before_text == after_text if before_text and after_text else None
            for metric in METRICS:
                before, after = metric_value(left, metric), metric_value(right, metric)
                output[f"baseline_{metric}"] = before
                output[f"candidate_{metric}"] = after
                output[f"delta_{metric}"] = None if before is None or after is None else after - before
            pairs.append(output)
    return pairs


def paired_summary(pairs: list[dict]) -> list[dict]:
    """Summarize each exact contrast across matched runs, not pooled unlike experiments."""
    groups = defaultdict(list)
    fields = (
        "cache_family",
        "dataset",
        "execution_mode",
        "cv_method",
        "n_samples_test",
        "attack_scope",
        "baseline",
        "candidate",
        "baseline_identity",
        "candidate_identity",
        "baseline_scientific_context",
        "candidate_scientific_context",
    )
    for pair in pairs:
        groups[tuple(pair.get(field) for field in fields)].append(pair)
    results = []
    for key, members in groups.items():
        for metric in METRICS:
            values = [
                (pair["experiment_run"], pair[f"delta_{metric}"])
                for pair in members
                if pair[f"delta_{metric}"] is not None
            ]
            result = dict(zip(fields, key))
            result.update(
                metric=metric, matched_runs=",".join(str(run) for run in sorted({p["experiment_run"] for p in members}))
            )
            result.update(calculate_metric_statistics(values, DIRECTIONS[metric]))
            results.append(result)
    return results


def rankings(rows: list[dict]) -> list[dict]:
    """Rank classifiers only inside a comparable run and design cohort."""
    groups = defaultdict(list)
    for row in rows:
        groups[factor_key(row, "Classifiers")].append(row)
    ranked = []
    for key, members in groups.items():

        def order(row):
            f1 = metric_value(row, "weighted_f1_score")
            acc = metric_value(row, "accuracy")
            return (-(f1 if f1 is not None else -1), -(acc if acc is not None else -1), row["cache_identity"])

        position = 0
        for row in sorted(members, key=order):
            rank = None
            if key is not None and metric_value(row, "weighted_f1_score") is not None:
                position += 1
                rank = position
            ranked.append({**row, "cohort_rank": rank, "cohort_size": len(members) if key is not None else None})
    return ranked
