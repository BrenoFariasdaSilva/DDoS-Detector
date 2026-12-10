"""Read-only methodology contrasts over canonical Stacking observations.

Each input row is one producer-validated cache identity in one persisted run.
These are descriptive observational contrasts, never causal estimates.
"""

from collections import defaultdict
from itertools import product
import json
import math
from statistics import mean, median, stdev
from typing import Any, cast

from utils.stacking import statistics_analysis as stats
from Dashboards.research.pareto import nondominated

MAX_PAIRS = 10_000
FACTORS = {
    "Augmentation": "augmentation",
    "Hyperparameters": "hp",
    "Feature_Selection": "feature",
    "Classifiers": "classifier",
}
F1 = "weighted_f1_score"
ACCURACY = "accuracy"


def _present(value: Any) -> bool:
    return stats.text(value) != ""


def _identity(row: dict) -> str:
    return f"{row.get('cache_family', '')}|{row.get('experiment_run', '')}|{row.get('cache_identity', '')}"


def _level(row: dict, dimension: str) -> str:
    if dimension == "Augmentation":
        identity = json.loads(row["cache_identity"])
        return "Original" if identity[2] == stats.ORIGINAL else f"Augmented {identity[3]}"
    return stats.level(row, dimension)


level = _level


def _quality(left: dict, right: dict, dimension: str) -> tuple[str, list[str]]:
    """Classify known confounds separately from unavailable historical evidence."""
    differences = []
    missing = []
    checked = ["Hardware", "device", "split_identity", "test_identity", "software_revision"]
    if dimension != "Feature_Selection":
        checked.append("features_list")
    if dimension not in {"Hyperparameters", "Classifiers"}:
        checked.append("hyperparameters")
    if dimension != "Augmentation":
        checked.extend(("generator_identity", "augmentation_policy", "n_samples_train"))
    for field in checked:
        a, b = left.get(field), right.get(field)
        if _present(a) and _present(b):
            if stats.text(a) != stats.text(b):
                differences.append(field)
        elif not _present(a) or not _present(b):
            missing.append(field)
    if differences:
        return "confounded", differences
    return ("historical" if missing else "strict"), missing


def _metrics(left: dict, right: dict, weight: float = 0.5) -> dict:
    result = {}
    for name in (
        "hyperparameters",
        "features_list",
        "n_features",
        "n_samples_train",
        "source_artifact",
        "source_row",
        "generator_identity",
        "augmentation_policy",
    ):
        result[f"baseline_{name}"] = left.get(name)
        result[f"candidate_{name}"] = right.get(name)
    for metric in stats.METRICS:
        a, b = stats.metric_value(left, metric), stats.metric_value(right, metric)
        result[f"baseline_{metric}"] = a
        result[f"candidate_{metric}"] = b
        result[f"delta_{metric}"] = None if a is None or b is None else b - a
        result[f"relative_{metric}_percent"] = None if a is None or b is None or a == 0 else 100 * (b - a) / a
        if metric in {F1, ACCURACY}:
            result[f"delta_{metric}_pp"] = None if a is None or b is None else 100 * (b - a)
    a, b = (stats.metric_value(left, m) for m in (F1, ACCURACY))
    c, d = (stats.metric_value(right, m) for m in (F1, ACCURACY))
    result["baseline_combined"] = None if a is None or b is None else weight * a + (1 - weight) * b
    result["candidate_combined"] = None if c is None or d is None else weight * c + (1 - weight) * d
    x, y = result["baseline_combined"], result["candidate_combined"]
    result["delta_combined_pp"] = None if x is None or y is None else 100 * (y - x)
    result["relative_combined_percent"] = None if x is None or y is None or x == 0 else 100 * (y - x) / x
    return result


def _feature_details(left: dict, right: dict) -> dict:
    """Compare actual selected original features only; PCA components are not original features."""
    result: dict[str, Any] = {
        "feature_count_delta": None,
        "feature_reduction_percent": None,
        "selected_feature_overlap": None,
    }
    # n_features is a count rather than a bounded classification metric.
    first, second = (stats.finite_number(row.get("n_features")) for row in (left, right))
    if (
        first is not None
        and second is not None
        and first > 0
        and second >= 0
        and first.is_integer()
        and second.is_integer()
    ):
        result["feature_count_delta"] = int(second - first)
        result["feature_reduction_percent"] = 100 * (first - second) / first
    if any("pca" in str(row.get("feature_set", "")).casefold() for row in (left, right)):
        return result
    try:
        left_features = json.loads(left.get("features_list") or "")
        right_features = json.loads(right.get("features_list") or "")
    except (ValueError, TypeError):
        return result
    if not all(
        isinstance(features, list)
        and features
        and all(isinstance(name, str) and name for name in features)
        and len(set(features)) == len(features)
        for features in (left_features, right_features)
    ):
        return result
    common = set(left_features) & set(right_features)
    result["selected_feature_overlap"] = {
        "common": len(common),
        "baseline": len(set(left_features)),
        "candidate": len(set(right_features)),
        "jaccard": len(common) / len(set(left_features) | set(right_features)),
    }
    return result


def analyze_pairs(
    rows: list[dict], dimension: str, baseline: str, candidate: str, *, weight: float = 0.5, limit: int = MAX_PAIRS
) -> dict[str, list[dict]]:
    """Match unique factor levels in exact producer contexts and runs."""
    if dimension not in FACTORS or baseline == candidate or not 0 <= weight <= 1:
        raise ValueError("Choose a supported dimension and two different levels")
    groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    audit: list[dict[str, Any]] = []
    for row in rows:
        key = stats.factor_key(row, dimension)
        if key is None:
            audit.append({"identity": _identity(row), "reason": "invalid matching context"})
            continue
        level = _level(row, dimension)
        if level in {baseline, candidate}:
            groups[key][level].append(row)
    if len(groups) > limit:
        raise ValueError("Comparison exceeds exact context budget; narrow the filters")
    pairs = []
    for key, levels in groups.items():
        a, b = levels.get(baseline, []), levels.get(candidate, [])
        if len(a) != 1 or len(b) != 1:
            reason = "ambiguous duplicate" if len(a) > 1 or len(b) > 1 else "missing counterpart"
            audit.append({"context": str(key), "reason": reason, "baseline_count": len(a), "candidate_count": len(b)})
            continue
        quality, evidence = _quality(a[0], b[0], dimension)
        pairs.append(
            {
                "dimension": dimension,
                "baseline": baseline,
                "candidate": candidate,
                "experiment_run": a[0]["experiment_run"],
                "cache_family": a[0]["cache_family"],
                "dataset": a[0]["dataset"],
                "baseline_identity": _identity(a[0]),
                "candidate_identity": _identity(b[0]),
                "baseline_cache_identity": a[0]["cache_identity"],
                "candidate_cache_identity": b[0]["cache_identity"],
                "evaluation_context": stats.context(a[0]),
                "environment": tuple(
                    stats.text(a[0].get(name))
                    for name in ("Hardware", "device", "split_identity", "test_identity", "software_revision")
                ),
                "classifier": a[0].get("model_name"),
                "feature_set": a[0].get("feature_set"),
                "hyperparameter_mode": a[0].get("hyperparameter_mode"),
                "quality": quality,
                "evidence_fields": evidence,
                **_metrics(a[0], b[0], weight),
                **(_feature_details(a[0], b[0]) if dimension == "Feature_Selection" else {}),
            }
        )
    return {"pairs": pairs, "audit": audit}


def paired_summary(pairs: list[dict], metric: str = F1, *, tolerance: float = 0.0) -> dict:
    """Summarize valid within-run deltas; n=1 has no dispersion estimate."""
    if metric not in stats.METRICS or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Choose a supported metric and nonnegative finite equality tolerance")
    values = [p[f"delta_{metric}"] for p in pairs if p.get(f"delta_{metric}") is not None]
    direction = stats.DIRECTIONS[metric]
    signed = values if direction == "higher" else [-value for value in values]
    return {
        "metric": metric,
        "n": len(values),
        "runs": sorted({p["experiment_run"] for p in pairs if p.get(f"delta_{metric}") is not None}),
        "mean": mean(values) if values else None,
        "median": median(values) if values else None,
        "sample_sd": stdev(values) if len(values) > 1 else None,
        "minimum": min(values) if values else None,
        "maximum": max(values) if values else None,
        "improved": sum(v > tolerance for v in signed),
        "unchanged": sum(abs(v) <= tolerance for v in signed),
        "worsened": sum(v < -tolerance for v in signed),
    }


def paired_f1_accuracy_categories(pairs: list[dict], *, tolerance: float = 0.0) -> dict[str, int]:
    """Partition both-metric-valid pairs into mutually exclusive change categories."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Equality tolerance must be nonnegative and finite")
    result = dict.fromkeys(
        ("both_improved", "both_worsened", "mixed", "one_unchanged", "both_unchanged", "missing_metric"), 0
    )
    for pair in pairs:
        f1, accuracy = pair.get("delta_weighted_f1_score"), pair.get("delta_accuracy")
        if f1 is None or accuracy is None:
            result["missing_metric"] += 1
            continue
        a = 1 if f1 > tolerance else -1 if f1 < -tolerance else 0
        b = 1 if accuracy > tolerance else -1 if accuracy < -tolerance else 0
        category = (
            "both_improved"
            if a == b == 1
            else (
                "both_worsened"
                if a == b == -1
                else "both_unchanged" if a == b == 0 else "one_unchanged" if a == 0 or b == 0 else "mixed"
            )
        )
        result[category] += 1
    return result


def paired_trimmed_sensitivity(pairs: list[dict], metric: str, fraction: float) -> dict:
    """Separately label an optional symmetric tail-trimmed descriptive mean."""
    if metric not in stats.METRICS or not math.isfinite(fraction) or not 0 <= fraction < 0.5:
        raise ValueError("Choose a supported metric and a trim fraction below one half")
    values = sorted(pair[f"delta_{metric}"] for pair in pairs if pair.get(f"delta_{metric}") is not None)
    count = int(len(values) * fraction)
    retained = values[count : len(values) - count] if values else []
    return {
        "valid_pairs": len(values),
        "trim_each_tail": count,
        "retained_pairs": len(retained),
        "trimmed_mean_delta": mean(retained) if retained else None,
    }


def rankings(rows: list[dict], weight: float = 0.5) -> dict[str, list[dict]]:
    """Three independent observation leaderboards within a user-selected cohort."""
    if not 0 <= weight <= 1:
        raise ValueError("Weight must be between zero and one")
    cohorts: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        context = stats.context(row)
        if context is None:
            continue
        f1, accuracy = stats.metric_value(row, F1), stats.metric_value(row, ACCURACY)
        environment = tuple(
            stats.text(row.get(name))
            for name in ("Hardware", "device", "split_identity", "test_identity", "software_revision")
        )
        scope = (context, environment, row["experiment_run"])
        cohorts[scope].append(
            {
                **row,
                "combined_score": None if f1 is None or accuracy is None else weight * f1 + (1 - weight) * accuracy,
                "rank_scope": scope,
            }
        )

    def ranked(metric: str, secondary: tuple[str, ...]) -> list[dict]:
        def value(row: dict, name: str) -> float:
            if name == "combined_score":
                result = row[name]
            else:
                result = stats.metric_value(row, name)
            return -result if result is not None else float("inf")

        result = []
        for scope in sorted(cohorts, key=str):
            eligible = [row for row in cohorts[scope] if value(row, metric) != float("inf")]
            eligible.sort(key=lambda row: (value(row, metric), *(value(row, m) for m in secondary), _identity(row)))
            previous = None
            rank = 0
            for position, row in enumerate(eligible, 1):
                score = value(row, metric)
                if score != previous:
                    rank = position
                eligible[position - 1] = {**row, "rank": rank}
                previous = score
            result.extend(eligible)
        return result

    return {
        "f1": ranked(F1, (ACCURACY,)),
        "accuracy": ranked(ACCURACY, (F1,)),
        "combined": ranked("combined_score", (F1, ACCURACY)),
    }


def ratio_triples(rows: list[dict], ratios: tuple[str, str, str], *, weight: float = 0.5) -> list[dict]:
    """Return only complete, unique three-ratio blocks from one run/context."""
    if len(set(ratios)) != 3 or not 0 <= weight <= 1:
        raise ValueError("Choose three distinct ratio levels")
    groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = stats.factor_key(row, "Augmentation")
        if key is not None:
            groups[key][_level(row, "Augmentation")].append(row)
    result = []
    for key, levels in groups.items():
        if not all(len(levels[level]) == 1 for level in ratios):
            continue
        a, b, c = (levels[level][0] for level in ratios)
        checks = [_quality(left, right, "Augmentation") for left, right in ((a, b), (a, c), (b, c))]
        if any(quality == "confounded" for quality, _ in checks):
            continue
        record = {
            "experiment_run": a["experiment_run"],
            "levels": ratios,
            "identities": tuple(_identity(row) for row in (a, b, c)),
            "quality": "historical" if any(quality == "historical" for quality, _ in checks) else "strict",
            "missing_evidence": sorted(set(field for _, fields in checks for field in fields)),
        }
        for metric in (F1, ACCURACY):
            values = [stats.metric_value(row, metric) for row in (a, b, c)]
            record[metric] = values
            record[f"deltas_{metric}"] = [
                None if x is None or y is None else y - x
                for x, y in ((values[0], values[1]), (values[0], values[2]), (values[1], values[2]))
            ]
        combined = [
            None if f1 is None or acc is None else weight * f1 + (1 - weight) * acc
            for f1, acc in zip(record[F1], record[ACCURACY])
        ]
        record["combined_score"] = combined
        record["deltas_combined_score"] = [
            None if x is None or y is None else y - x
            for x, y in ((combined[0], combined[1]), (combined[0], combined[2]), (combined[1], combined[2]))
        ]
        result.append(record)
    return result


def ratio_triple_audit(rows: list[dict], ratios: tuple[str, str, str]) -> list[dict]:
    """Explain incomplete, ambiguous, and known-confounded three-ratio contexts."""
    if len(set(ratios)) != 3:
        raise ValueError("Choose three distinct ratio levels")
    groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = stats.factor_key(row, "Augmentation")
        if key is not None:
            groups[key][_level(row, "Augmentation")].append(row)
    audit: list[dict[str, Any]] = []
    for key, levels in groups.items():
        counts = {level: len(levels[level]) for level in ratios}
        if any(count != 1 for count in counts.values()):
            audit.append(
                {
                    "context": str(key),
                    "reason": "ambiguous duplicate" if any(count > 1 for count in counts.values()) else "missing ratio",
                    "level_counts": counts,
                }
            )
            continue
        a, b, c = (levels[level][0] for level in ratios)
        checks = [_quality(left, right, "Augmentation") for left, right in ((a, b), (a, c), (b, c))]
        differences = sorted(set(field for _, fields in checks for field in fields))
        if any(quality == "confounded" for quality, _ in checks):
            audit.append({"context": str(key), "reason": "confounded", "evidence_fields": differences})
    return audit


def interactions(
    rows: list[dict], dimensions: tuple[str, str], levels: tuple[tuple[str, str], tuple[str, str]], metric: str = F1
) -> list[dict]:
    """Compute difference-in-differences from complete 2x2 blocks only."""
    a, b = dimensions
    if a == b or a not in FACTORS or b not in FACTORS:
        raise ValueError("Choose two distinct supported dimensions")
    groups: dict[tuple, dict[tuple[str, str], list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scope = stats.context(row)
        if scope is None:
            continue
        factors = stats.factors(row)
        locked = tuple((name, value) for name, value in factors.items() if name not in {FACTORS[a], FACTORS[b]})
        key = (row["experiment_run"], scope, locked)
        groups[key][(_level(row, a), _level(row, b))].append(row)
    output: list[dict] = []
    for key, cells in groups.items():
        requested = list(product(*levels))
        if not all(len(cells[cell]) == 1 for cell in requested):
            continue
        r00, r01, r10, r11 = (cells[cell][0] for cell in requested)
        values = [stats.metric_value(row, metric) for row in (r00, r01, r10, r11)]
        if any(value is None for value in values):
            continue
        m00, m01, m10, m11 = values
        assert m00 is not None and m01 is not None and m10 is not None and m11 is not None
        qualities = [
            _quality(left, right, dimension)[0]
            for left, right, dimension in ((r00, r10, a), (r01, r11, a), (r00, r01, b), (r10, r11, b))
        ]
        if "confounded" in qualities:
            continue
        output.append(
            {
                "experiment_run": r00["experiment_run"],
                "dimensions": dimensions,
                "levels": levels,
                "metric": metric,
                "interaction": m11 - m01 - m10 + m00,
                "values": values,
                "identities": tuple(_identity(row) for row in (r00, r01, r10, r11)),
                "quality": "historical" if "historical" in qualities else "strict",
            }
        )
    return output


def interaction_matrix(
    rows: list[dict], dimensions: tuple[str, str], levels: tuple[tuple[str, str], tuple[str, str]], metric: str = F1
) -> list[dict]:
    """Show observed or missing cells of user-requested 2x2 blocks, without imputing values."""
    first, second = dimensions
    if first == second or first not in FACTORS or second not in FACTORS or metric not in stats.METRICS:
        raise ValueError("Choose two distinct supported factors and a metric")
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in levels):
        raise ValueError("Choose two distinct levels per factor")
    groups: dict[tuple, dict[tuple[str, str], list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scope = stats.context(row)
        if scope is None:
            continue
        factors = stats.factors(row)
        locked = tuple(
            (name, value) for name, value in factors.items() if name not in {FACTORS[first], FACTORS[second]}
        )
        key = (row["experiment_run"], scope, locked)
        groups[key][(_level(row, first), _level(row, second))].append(row)
    if len(groups) > MAX_PAIRS:
        raise ValueError("Interaction matrix exceeds exact context budget; narrow the filters")
    output = []
    for key, cells in groups.items():
        if not any(cells[cell] for cell in product(*levels)):
            continue
        for a_level, b_level in product(*levels):
            candidates = cells[(a_level, b_level)]
            value = stats.metric_value(candidates[0], metric) if len(candidates) == 1 else None
            output.append(
                {
                    "experiment_run": key[0],
                    "evaluation_context": key[1],
                    "locked_factors": key[2],
                    "factor_a": first,
                    "level_a": a_level,
                    "factor_b": second,
                    "level_b": b_level,
                    "status": (
                        "missing"
                        if not candidates
                        else "ambiguous" if len(candidates) > 1 else "missing_metric" if value is None else "observed"
                    ),
                    "value": value,
                    "identity": _identity(candidates[0]) if len(candidates) == 1 else None,
                }
            )
    return output


def _selected(row: dict, identity: str) -> bool:
    return identity in {row.get("cache_identity"), _identity(row)}


def _joint_record(left: dict, right: dict, weight: float = 0.5) -> dict:
    before, after = stats.factors(left), stats.factors(right)
    changed = [name for name in before if before[name] != after[name]]
    differences = []
    missing = []
    if (
        "augmentation" in changed
        and {before["augmentation"][0], after["augmentation"][0]} != {stats.ORIGINAL, stats.AUGMENTED}
        and before["augmentation"][0] != after["augmentation"][0]
    ):
        differences.append("evaluation_mode")
    if "augmentation" in changed and not {before["augmentation"][0], after["augmentation"][0]} <= {
        stats.ORIGINAL,
        stats.AUGMENTED,
    }:
        differences.append("synthetic_test_mode")
    checked = ["Hardware", "device", "split_identity", "test_identity", "software_revision"]
    if "feature" not in changed:
        checked.append("features_list")
    if "hp" not in changed and "classifier" not in changed:
        checked.append("hyperparameters")
    if "augmentation" not in changed:
        checked.extend(("generator_identity", "augmentation_policy", "n_samples_train"))
    for field in checked:
        a, b = left.get(field), right.get(field)
        if _present(a) and _present(b) and stats.text(a) != stats.text(b):
            differences.append(field)
        elif not _present(a) or not _present(b):
            missing.append(field)
    quality = "confounded" if differences else "historical" if missing else "strict"
    return {
        "experiment_run": left["experiment_run"],
        "cache_family": left["cache_family"],
        "dataset": left["dataset"],
        "baseline_identity": _identity(left),
        "candidate_identity": _identity(right),
        "baseline_cache_identity": left["cache_identity"],
        "candidate_cache_identity": right["cache_identity"],
        "evaluation_context": stats.context(left),
        "environment": tuple(
            stats.text(left.get(name))
            for name in ("Hardware", "device", "split_identity", "test_identity", "software_revision")
        ),
        "changed_factors": changed,
        "baseline_factors": before,
        "candidate_factors": after,
        "quality": quality,
        "evidence_fields": differences if differences else missing,
        **_metrics(left, right, weight),
    }


def joint_configuration_pairs(
    rows: list[dict], baseline_identity: str, candidate_identity: str, *, weight: float = 0.5
) -> dict:
    """Compare selected identities only in the same family, run, and recorded evaluation context."""
    if baseline_identity == candidate_identity:
        raise ValueError("Choose distinct configurations")
    if not 0 <= weight <= 1:
        raise ValueError("Weight must be between zero and one")
    grouped: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    audit: list[dict[str, Any]] = []
    for row in rows:
        side = (
            "baseline"
            if _selected(row, baseline_identity)
            else "candidate" if _selected(row, candidate_identity) else None
        )
        if side is None:
            continue
        scope = stats.context(row)
        if scope is None:
            audit.append({"identity": _identity(row), "reason": "invalid matching context"})
            continue
        grouped[(row["experiment_run"], scope)][side].append(row)
    pairs = []
    for key, sides in grouped.items():
        a, b = sides.get("baseline", []), sides.get("candidate", [])
        if len(a) == len(b) == 1:
            pairs.append(_joint_record(a[0], b[0], weight))
        else:
            audit.append(
                {
                    "context": str(key),
                    "reason": "ambiguous duplicate" if len(a) > 1 or len(b) > 1 else "missing counterpart",
                    "baseline_count": len(a),
                    "candidate_count": len(b),
                }
            )
    return {"pairs": pairs, "audit": audit}


def one_factor_removals(rows: list[dict], reference_identity: str, *, weight: float = 0.5) -> dict:
    """Find observed one-factor alternatives to an explicitly selected reference."""
    references = [row for row in rows if _selected(row, reference_identity)]
    if not 0 <= weight <= 1:
        raise ValueError("Weight must be between zero and one")
    if len(references) * len(rows) > 2_000_000:
        raise ValueError("Ablation exceeds exact comparison budget; narrow the filters")
    pairs = []
    audit: list[dict[str, Any]] = []
    reference_counts: dict[tuple, int] = defaultdict(int)
    for reference in references:
        reference_counts[(reference.get("experiment_run"), stats.context(reference))] += 1
    for reference in references:
        scope = stats.context(reference)
        if scope is None:
            audit.append({"identity": _identity(reference), "reason": "invalid matching context"})
            continue
        if reference_counts[(reference["experiment_run"], scope)] != 1:
            audit.append({"identity": _identity(reference), "reason": "ambiguous reference"})
            continue
        ref_factors = stats.factors(reference)
        candidates: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in rows:
            if row is reference or row["experiment_run"] != reference["experiment_run"] or stats.context(row) != scope:
                continue
            changed = [name for name, value in ref_factors.items() if stats.factors(row)[name] != value]
            if len(changed) == 1:
                candidates[(changed[0], str(stats.factors(row)[changed[0]]))].append(row)
        for level, alternatives in candidates.items():
            if len(alternatives) != 1:
                audit.append({"identity": _identity(reference), "level": level, "reason": "ambiguous duplicate"})
                continue
            record = _joint_record(reference, alternatives[0], weight)
            record["reference_identity"] = _identity(reference)
            pairs.append(record)
    return {"pairs": pairs, "audit": audit}


def aggregate_rankings(rows: list[dict], weight: float = 0.5, *, common_runs: bool = True) -> dict:
    """Rank per-configuration means within each evaluation context and metric-valid run intersection."""
    if not 0 <= weight <= 1:
        raise ValueError("Weight must be between zero and one")
    grouped: dict[tuple, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        scope = stats.context(row)
        if scope is None:
            continue
        environment = tuple(
            stats.text(row.get(name))
            for name in ("Hardware", "device", "split_identity", "test_identity", "software_revision")
        )
        key = (row["cache_family"], scope, environment)
        identity = row["cache_identity"]
        run = row["experiment_run"]
        if run in grouped[key][identity]:
            # Ambiguous duplicate observations cannot enter an aggregate.
            grouped[key][identity][run] = {}
        else:
            grouped[key][identity][run] = row
    output: dict[str, list[dict]] = {"f1": [], "accuracy": [], "combined": []}
    for scope, configs in grouped.items():
        for label in output:
            eligible: dict[str, dict[int, tuple[dict, float]]] = {}
            for identity, run_rows in configs.items():
                valid = {}
                for run, row in run_rows.items():
                    f1, acc = stats.metric_value(row, F1), stats.metric_value(row, ACCURACY)
                    value = (
                        f1
                        if label == "f1"
                        else (
                            acc
                            if label == "accuracy"
                            else (None if f1 is None or acc is None else weight * f1 + (1 - weight) * acc)
                        )
                    )
                    if value is not None:
                        valid[run] = (row, value)
                if valid:
                    eligible[identity] = valid
            shared = set.intersection(*(set(runs) for runs in eligible.values())) if eligible else set()
            if common_runs and not shared:
                continue
            ranked = []
            for identity, valid_runs in eligible.items():
                selected = sorted(shared if common_runs else valid_runs)
                if not selected:
                    continue
                values = [valid_runs[run][1] for run in selected]
                ranked.append(
                    {
                        "cache_identity": identity,
                        "cache_family": scope[0],
                        "evaluation_context": scope[1],
                        "rank_scope": scope,
                        "environment": scope[2],
                        "representative": valid_runs[selected[0]][0],
                        "mean_score": mean(values),
                        "sample_sd": stdev(values) if len(values) > 1 else None,
                        "observed_runs": selected,
                        "n": len(values),
                        "available_runs": sorted(valid_runs),
                    }
                )
            ranked.sort(key=lambda item: (-cast(float, item["mean_score"]), str(item["cache_identity"])))
            previous = None
            rank = 0
            for position, item in enumerate(ranked, 1):
                if item["mean_score"] != previous:
                    rank = position
                item["rank"] = rank
                previous = item["mean_score"]
            output[label].extend(ranked)
    return output


def paired_configuration_summaries(
    pairs: list[dict], metric: str = F1, selected_runs: tuple[int, ...] | None = None
) -> list[dict]:
    """Summarize the same directional contrast over distinct persisted runs."""
    if metric not in stats.METRICS:
        raise ValueError("Unsupported metric")
    grouped: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    provenance: dict[tuple, dict[int, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        value = pair.get(f"delta_{metric}")
        if value is None:
            continue
        key = (
            pair.get("cache_family"),
            pair.get("dataset"),
            pair.get("evaluation_context"),
            pair.get("baseline_cache_identity"),
            pair.get("candidate_cache_identity"),
            pair.get("quality"),
        )
        grouped[key][pair["experiment_run"]].append(value)
        provenance[key][pair["experiment_run"]].append(pair.get("environment") or ())
    result = []
    for key, by_run in grouped.items():
        valid = {run: values[0] for run, values in by_run.items() if len(values) == 1}
        if not valid:
            continue
        values = [valid[run] for run in sorted(valid)]
        environment_names = ("Hardware", "device", "split_identity", "test_identity", "software_revision")
        environment_by_run = {run: dict(zip(environment_names, provenance[key][run][0])) for run in sorted(valid)}
        variation = [
            name
            for name in ("Hardware", "device", "software_revision")
            if len({environment_by_run[run].get(name, "") for run in valid}) > 1
        ]
        result.append(
            {
                "cache_family": key[0],
                "dataset": key[1],
                "evaluation_context": key[2],
                "environment_by_run": environment_by_run,
                "environment_variation": variation,
                "baseline_cache_identity": key[3],
                "candidate_cache_identity": key[4],
                "quality": key[5],
                "metric": metric,
                "n": len(values),
                "run_ids": sorted(valid),
                "missing_runs": sorted(set(selected_runs or ()) - set(valid)),
                "mean_delta": mean(values),
                "median_delta": median(values),
                "sample_sd": stdev(values) if len(values) > 1 else None,
                "minimum": min(values),
                "maximum": max(values),
                "ci_lower": None,
                "ci_upper": None,
                "duplicate_run_exclusions": sorted(run for run, items in by_run.items() if len(items) > 1),
            }
        )
    return sorted(
        result,
        key=lambda item: (
            str(item["baseline_cache_identity"]),
            str(item["candidate_cache_identity"]),
            str(item["evaluation_context"]),
        ),
    )


def paired_run_inference(summaries: list[dict], *, alpha: float, independent_runs: bool) -> list[dict]:
    """Optional paired t intervals/tests over verified independent run contrasts.

    Holm correction covers all eligible contrasts in this single requested family.
    Missing provenance, repeated evaluation identities, or degenerate variance
    retain a descriptive-only result.
    """
    if not 0 < alpha < 0.5:
        raise ValueError("Significance threshold must be between zero and one half")
    from scipy.stats import t

    from Dashboards.research.statistical import holm

    output = []
    tested = []
    for summary in summaries:
        row = dict(summary)
        row.update(ci_lower=None, ci_upper=None, p_two_sided=None, p_holm=None, effect_dz=None)
        reasons = []
        if not independent_runs:
            reasons.append("independent replication not affirmed")
        if row["quality"] != "strict":
            reasons.append("comparison evidence is not strict")
        if row["n"] < 3:
            reasons.append("fewer than three distinct paired runs")
        if row["environment_variation"]:
            reasons.append("environment changes across runs")
        environments = row["environment_by_run"]
        for field in ("split_identity", "test_identity"):
            identifiers = [environment.get(field) for environment in environments.values()]
            if not identifiers or any(not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
                reasons.append(f"distinct {field} not established")
        sd = row["sample_sd"]
        if sd is None or sd <= 0:
            reasons.append("paired variance is unavailable or zero")
        if reasons:
            row["inference_state"] = "; ".join(reasons)
        else:
            n = row["n"]
            center = row["mean_delta"]
            se = sd / n**0.5
            critical = float(t.ppf(1 - alpha / 2, n - 1))
            row["ci_lower"] = center - critical * se
            row["ci_upper"] = center + critical * se
            row["p_two_sided"] = float(2 * t.sf(abs(center / se), n - 1))
            row["effect_dz"] = center / sd
            row["inference_state"] = "paired t; independent runs affirmed; Holm family"
            tested.append(row)
        output.append(row)
    if tested:
        corrected = holm([row["p_two_sided"] for row in tested])
        for row, adjusted in zip(tested, corrected):
            row["p_holm"] = adjusted
            row["holm_significant"] = adjusted < alpha
    return output


def pareto_tradeoff(rows: list[dict], metric: str = F1, cost_metric: str = "elapsed_time_s") -> list[dict]:
    """Flag exact nondominated, complete-case observations within comparable run cohorts."""
    if metric not in stats.METRICS or stats.DIRECTIONS[metric] != "higher":
        raise ValueError("Quality metric must be higher-is-better")
    if cost_metric not in stats.METRICS or stats.DIRECTIONS[cost_metric] != "lower":
        raise ValueError("Cost metric must be lower-is-better")
    grouped: dict[tuple, list[tuple[dict, float, float]]] = defaultdict(list)
    for row in rows:
        context = stats.context(row)
        quality, cost = stats.metric_value(row, metric), stats.metric_value(row, cost_metric)
        if context is None or quality is None or cost is None:
            continue
        environment = tuple(
            stats.text(row.get(name))
            for name in ("Hardware", "device", "split_identity", "test_identity", "software_revision")
        )
        grouped[(row["experiment_run"], context, environment)].append((row, cost, quality))
    output: list[dict] = []
    for scope, records in grouped.items():
        flags = nondominated([item[1] for item in records], [item[2] for item in records])
        output.extend(
            {
                "identity": _identity(row),
                "run": row["experiment_run"],
                "scope": scope,
                "cost_metric": cost_metric,
                "cost": cost,
                "quality_metric": metric,
                "quality": quality,
                "pareto_optimal": flag,
            }
            for (row, cost, quality), flag in zip(records, flags)
        )
    return output


def feature_count_tradeoff(rows: list[dict], metric: str = F1) -> list[dict]:
    """Return complete-case feature-count points; PCA counts remain components."""
    if metric not in stats.METRICS:
        raise ValueError("Unsupported metric")
    output = []
    for row in rows:
        score = stats.metric_value(row, metric)
        count = stats.finite_number(row.get("n_features"))
        context = stats.context(row)
        if score is None or count is None or count <= 0 or not count.is_integer() or context is None:
            continue
        output.append(
            {
                "identity": _identity(row),
                "experiment_run": row["experiment_run"],
                "evaluation_context": context,
                "feature_set": row.get("feature_set"),
                "feature_count": int(count),
                "feature_count_kind": (
                    "components" if "PCA" in stats.text(row.get("feature_set")).upper() else "selected features"
                ),
                "metric": metric,
                "score": score,
            }
        )
    return output
