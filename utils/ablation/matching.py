"""Index within-run controls and grade the evidence for observed contrasts."""

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from utils.stacking import statistics_analysis as stats
from utils.stacking.statistics_summary import finite_number
from utils.stacking.statistics_identity import persisted_value, token

from .observations import CONTEXT, OUTCOME_FIELDS, SCORES, Result, verified_terms

FACTORS = (
    "feature",
    "augmentation",
    "hp",
    "classifier",
    "augmentation_method",
    "architecture",
    "base_classifiers",
    "feature_groups",
)
DEPENDENT = {
    "feature": {"n_features", "feature_selection_enabled", "feature_groups"},
    "feature_groups": {"n_features", "feature_selection_enabled"},
    "augmentation": {"data_augmentation_enabled"},
    "hp": {"hyperparameters_enabled"},
    "classifier": {"classifier_type", "architecture", "base_classifiers"},
}


@dataclass(frozen=True)
class Contrast:
    """Describe an observed, directional comparison or a reason for exclusion."""

    factor: str
    reference: str
    candidate: str | None
    grade: str
    reason: str
    deltas: dict[str, float]
    comparable_hardware: bool = False


def level(row: dict[str, Any], factor: str) -> str:
    """Return an explicit level without guessing absent modes."""
    values = stats.factors(row)
    if factor == "augmentation":
        return values[factor][2]
    if factor in values:
        return " / ".join(part for part in values[factor] if part)
    return stats.text(row.get(factor))


def _seeds(value: Any) -> dict[str, Any]:
    """Keep nested randomization controls even when estimator parameters vary."""
    if isinstance(value, list):
        value = dict(enumerate(value))
    if not isinstance(value, dict):
        return {}
    result = {}
    for key, child in value.items():
        if str(key).split("__")[-1] in {"seed", "random_state", "random_seed"}:
            result[str(key)] = child
        elif nested := _seeds(child):
            result[str(key)] = nested
    return result


def controls(row: dict[str, Any], varying: frozenset[str]) -> str:
    """Hash non-target controls and preserve recorded partition and seed evidence."""
    omit = set(varying)
    for factor in varying:
        omit.update(DEPENDENT.get(factor, set()))
    fields = (
        set(CONTEXT)
        | set(OUTCOME_FIELDS).intersection(row)
        | {key for key in row if key.endswith(("_sha256", "_hash"))}
    )
    fields.update(("cache_family", "n_samples_train", "data_source", "experiment_mode"))
    if "augmentation" in varying:
        omit.update(("n_samples_train", "data_source", "experiment_mode"))

    if "augmentation_method" in varying:
        omit.add("data_source")
    if "feature_groups" in varying:
        omit.add("feature")
    settings = {field: row.get(field) for field in fields - omit}
    factors = stats.factors(row)
    settings["levels"] = {key: value for key, value in factors.items() if key not in omit and key != "augmentation"}
    if "augmentation" not in varying:
        settings["ratio"] = level(row, "augmentation")
    if not varying.intersection({"feature", "feature_groups"}):
        settings["features"] = persisted_value(row, "features_list")
    if not varying.intersection({"hp", "classifier"}):
        settings["parameters"] = persisted_value(row, "hyperparameters")
    settings["model_seeds"] = _seeds(persisted_value(row, "hyperparameters"))
    settings["attack_scope"] = stats.context(row)
    return token(settings)


def exclusion(row: dict[str, Any]) -> str:
    """Return a diagnostic for an incomplete or incompatible evaluation."""
    if row.get("experiment_mode") not in (stats.ORIGINAL, stats.AUGMENTED):
        return "Unsupported evaluation population"
    population = stats.text(row.get("evaluation_population")).casefold()
    if population and population not in {"real_test", "real_validation", "test", "validation", "original"}:
        return "Unsupported evaluation population"
    if not row.get("experiment_run") or stats.context(row) is None:
        return "Missing run or evaluation context"
    if not stats.text(row.get("classifier_type")) or not stats.text(row.get("model")):
        return "Missing classifier context"
    if not all(parts[0] for parts in stats.factors(row).values()):
        return "Missing controlled factor"
    ratio = finite_number(level(row, "augmentation"))
    if ratio is None or ratio < 0 or (ratio == 0) != (row["experiment_mode"] == stats.ORIGINAL):
        return "Inconsistent augmentation level"
    if row["execution_mode"] not in {"combined_files", "separate_files"}:
        return "Unknown execution mode"
    if not math.isfinite(ratio * 100) or stats.factor_key(row, "Augmentation") is None:
        return "Inconsistent augmentation source"
    return ""


def _verified(row: dict[str, Any]) -> bool:
    """Require explicit cryptographic fingerprints of the source and held-out membership."""

    def digest(key: str) -> bool:
        return bool(re.fullmatch("[a-fA-F0-9]{64}", stats.text(row.get(key))))

    return (
        bool(stats.text(row.get("task")))
        and verified_terms(row)
        and digest("dataset_sha256")
        and (digest("test_indices_sha256") or digest("test_population_sha256"))
        and digest("train_indices_sha256")
        and bool(stats.text(row.get("hyperparameters")))
        and bool(stats.text(row.get("seed")) or stats.text(row.get("random_state")))
    )


def compare(left: Result, right: Result, factor: str, *, strict: bool = False) -> Contrast:
    """Compare one explicit pair, using candidate minus reference in native units."""
    a, b = left.row, right.row
    if factor not in FACTORS:
        raise ValueError(f"Unknown factor {factor}")
    varying = frozenset({factor})
    reason = exclusion(a) or exclusion(b)
    if not reason and controls(a, varying) != controls(b, varying):
        reason = "Evaluation context or non-target controls differ"
    first, second = level(a, factor), level(b, factor)
    if not first or not second or first == second:
        reason = "No distinct observed levels"
    if reason:
        return Contrast(factor, left.identity, right.identity, "D", reason, {})
    grade = "A" if _verified(a) and _verified(b) else "B"
    reason = "Verified membership" if grade == "A" else "Metadata match only"
    if strict and grade != "A":
        return Contrast(factor, left.identity, right.identity, grade, "Strict mode requires verified evidence", {})
    same = bool(a.get("Hardware") and a["Hardware"] == b.get("Hardware"))
    deltas = {}
    for name in SCORES:
        if name.endswith("_s") and not same:
            continue
        before, after = stats.metric_value(a, name), stats.metric_value(b, name)
        if before is not None and after is not None:
            deltas[name] = after - before
    return Contrast(factor, left.identity, right.identity, grade, reason, deltas, same)


def match(
    observations: Iterable[Result],
    factor: str,
    *,
    reference: str | None = None,
    strict: bool = False,
    limit: int = 100_000,
) -> list[Contrast]:
    """Compare unique observed levels within exact groups, bounding output before enumeration."""
    return list(iter_matches(observations, factor, reference=reference, strict=strict, limit=limit))


def iter_matches(
    observations: Iterable[Result],
    factor: str,
    *,
    reference: str | None = None,
    strict: bool = False,
    limit: int = 100_000,
) -> Iterator[Contrast]:
    """Compare unique observed levels within exact groups, bounding output before enumeration."""
    if factor not in FACTORS or limit < 1:
        raise ValueError("Invalid factor or comparison limit")
    from .indexed import blocks
    from .storage import CURRENT

    output: list[Contrast] = []
    store = CURRENT.get()
    grouped: Iterable[dict[str, list[Result]]]
    if store is not None:
        grouped = blocks(store, observations, factor, output)
    else:
        groups: dict[str, dict[str, list[Result]]] = defaultdict(lambda: defaultdict(list))
        for item in sorted(observations, key=lambda entry: entry.identity):
            reason = exclusion(item.row)
            value = level(item.row, factor)
            if reason or not value:
                output.append(Contrast(factor, item.identity, None, "C", reason or "Unrecorded level", {}))
                continue
            groups[controls(item.row, frozenset({factor}))][value].append(item)
        grouped = groups.values()
    count = 0
    for levels in grouped:
        if output:
            yield from output
            output.clear()
        unique = {}
        for label, members in levels.items():
            if len(members) == 1:
                unique[label] = members[0]
            else:
                yield from (Contrast(factor, m.identity, None, "D", "Ambiguous level", {}) for m in members)
        if len(unique) < 2 or (reference is not None and reference not in unique):
            yield from (Contrast(factor, m.identity, None, "E", "Missing counterpart", {}) for m in unique.values())
            continue
        count += len(unique) - 1 if reference is not None else math.comb(len(unique), 2)
        if count > limit:
            raise ValueError("Comparison budget exceeded. Narrow the selection.")
        preferred = reference or {"feature": "Full Features", "hp": "default"}.get(factor)
        labels = sorted(unique, key=lambda key: (key != preferred, float(key) if factor == "augmentation" else key))
        for first, second in combinations(labels, 2):
            if reference is not None and first != reference:
                break
            yield compare(unique[first], unique[second], factor, strict=strict)
    yield from output
