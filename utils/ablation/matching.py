"""Index within-run controls and grade the evidence for observed contrasts."""

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from utils.stacking import statistics_analysis as stats
from utils.stacking.cache_identity import augmented_training_count_matches, scientific_parameters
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
    return token(_control_fields(row, varying))


def _control_fields(row: dict[str, Any], varying: frozenset[str]) -> dict[str, Any]:
    """Use the same dimensions for matching and explaining rejected pairs."""
    omit = set(varying)
    for factor in varying:
        omit.update(DEPENDENT.get(factor, set()))
    fields = (
        set(CONTEXT)
        | set(OUTCOME_FIELDS).intersection(row)
        | {key for key in row if key.endswith(("_sha256", "_hash"))}
    )
    fields.update(("cache_family", "n_samples_train", "data_source", "experiment_mode", "random_seed", "split_seed"))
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
    return settings


_SEED_KEYS = ("seed", "random_state", "random_seed")
_TEST_KEYS = ("test_indices_sha256", "test_population_sha256")
_UNKNOWN = {"unknown", "missing", "not recorded", "not available", "unavailable", "unspecified", "null", "n/a", "na"}


def _seed(value: Any) -> int | None:
    """Accept unsigned 32-bit integers or their decimal CSV representation, including zero."""
    if type(value) not in (int, str) or not re.fullmatch(r"[0-9]{1,10}", str(value).strip()):
        return None
    number = int(value)
    return number if number < 2**32 else None


def _seeds_present(row: dict[str, Any]) -> list[int | None]:
    return [_seed(row[key]) for key in (*_SEED_KEYS, "split_seed") if row.get(key) not in (None, "")]


def _digest(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    return value.lower() if isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value) else ""


def _conflict(row: dict[str, Any]) -> str:
    """Contradictory evidence cannot be used even for descriptive matching."""
    if row.get("_run_status") == "conflict":
        return stats.text(row.get("_run_reason")) or "Conflicting run evidence"
    if len(set(_seeds_present(row)) - {None}) > 1:
        return "Conflicting seed aliases " + ", ".join(
            key for key in (*_SEED_KEYS, "split_seed") if row.get(key) not in (None, "")
        )
    source = _digest(row, "dataset_sha256")
    train = _digest(row, "train_indices_sha256")
    held_out = {_digest(row, key) for key in _TEST_KEYS} - {""}
    if train in held_out:
        return "Training and held-out membership digests coincide"
    if source and (source == train or source in held_out):
        return "Source and partition digests coincide"
    return ""


def exclusion(row: dict[str, Any]) -> str:
    """Return a diagnostic for an incomplete or incompatible evaluation."""
    if conflict := _conflict(row):
        return conflict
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


def _named(value: Any) -> bool:
    return isinstance(value, str) and bool(stats.text(value)) and value.strip().casefold() not in _UNKNOWN


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate setting")
    return result


def _substantive(value: Any) -> bool:
    """Require at least one recorded value beyond empty containers, nulls and placeholders."""
    if isinstance(value, dict):
        return any(_substantive(v) for v in value.values())
    if isinstance(value, list):
        return any(_substantive(v) for v in value)
    return type(value) in (int, float, bool) or _named(value)


def _parameters(value: Any) -> bool:
    """Validate raw settings before JSON parsing or run-relative seed normalization loses information."""

    def valid(item: Any) -> bool:
        if isinstance(item, dict):
            return all(
                _named(key) and (_seed(child) is not None if key.split("__")[-1] in _SEED_KEYS else valid(child))
                for key, child in item.items()
            )
        if isinstance(item, list):
            return all(valid(child) for child in item)
        return (
            item is None or type(item) in (int, bool) or (type(item) is float and math.isfinite(item)) or _named(item)
        )

    try:
        if isinstance(value, str):
            value = json.loads(value, object_pairs_hook=_unique_object)
        return isinstance(value, dict) and valid(value) and _substantive(scientific_parameters(value))
    except (ValueError, RecursionError):
        return False


def _gap(row: dict[str, Any]) -> str:
    """Identify the first missing requirement for a membership-verified observation."""
    if row.get("_run_status") not in (None, "verified"):
        return stats.text(row.get("_run_reason")) or "Run evidence is incomplete"
    for field in (
        "dataset",
        "model",
        "model_name",
        "classifier_type",
        "cv_method",
        "feature_set",
        "hyperparameter_mode",
    ):
        if not _named(row.get(field)):
            return f"Missing or invalid {field}"
    if not _named(row.get("task")) or not any(c.isalpha() for c in row["task"]):
        return "Missing or invalid task"
    seeds = _seeds_present(row)
    if not seeds or None in seeds:
        return "Missing or invalid seed"
    for key in ("n_samples_train", "n_samples_test"):
        if type(row.get(key)) is not int or row[key] < 1:
            return f"Missing or invalid {key}"
    for key in ("dataset_sha256", "train_indices_sha256"):
        if not _digest(row, key):
            return f"Missing or invalid {key}"
    held_out = [_digest(row, key) for key in _TEST_KEYS if row.get(key) not in (None, "")]
    if not held_out or not all(held_out):
        return "Missing or invalid held-out membership digest"
    if not verified_terms(row):
        return "Missing or invalid features or class vocabulary"
    if not _parameters(row.get("hyperparameters")):
        return "Missing or invalid scientific hyperparameters"
    return ""


def _verified(row: dict[str, Any]) -> bool:
    """Share the observation-level grade with cross-dataset classifier rankings."""
    return not _conflict(row) and not _gap(row)


def classifier_signature(row: dict[str, Any]) -> str:
    """Identify a measured classifier independently of display names."""
    fields = ("model", "classifier_type", "architecture", "base_classifiers", "hyperparameters")
    return token([persisted_value(row, key) for key in fields])


def _contrast_gap(a: dict[str, Any], b: dict[str, Any], factor: str) -> str:
    gaps = list(dict.fromkeys(reason for row in (a, b) if (reason := _gap(row))))
    if gaps:
        return ". ".join(gaps)
    if factor == "classifier" and classifier_signature(a) == classifier_signature(b):
        return "Classifier labels differ without a recorded model change"
    if factor in {"feature_groups", "base_classifiers"}:
        groups = []
        for row in (a, b):
            items = persisted_value(row, factor)
            if not isinstance(items, list) or not items or not all(_named(name) for name in items):
                return f"Missing or invalid {factor} membership"
            names = {name.strip() for name in items}
            if len(names) != len(items):
                return f"Duplicate {factor} membership"
            groups.append(names)
        if len(groups[0] ^ groups[1]) != 1:
            return f"No single observed {factor} removal"
    if factor in {"architecture", "augmentation_method"} and any(
        not _substantive(persisted_value(row, factor)) for row in (a, b)
    ):
        return f"Missing or invalid {factor}"
    key = {"feature": "features_list", "feature_groups": "features_list", "hp": "hyperparameters"}.get(factor)
    if key and persisted_value(a, key) == persisted_value(b, key):
        return f"Distinct labels without a recorded change in {key}"
    return ""


def training_count_matches(original: int, augmented: dict[str, Any]) -> bool:
    """Apply the same realized population bounds as Stacking cache admission."""
    ratio = finite_number(augmented.get("augmentation_ratio"))
    if ratio is None or not math.isfinite(original * ratio):
        return False
    task = dict(original_train_count=original, augmentation_ratio=ratio)
    return augmented_training_count_matches(task, augmented.get("n_samples_train"))


def compare(left: Result, right: Result, factor: str, *, strict: bool = False) -> Contrast:
    """Compare one explicit pair, using candidate minus reference in native units."""
    a, b = left.row, right.row
    if factor not in FACTORS:
        raise ValueError(f"Unknown factor {factor}")
    varying = frozenset({factor})
    reason = exclusion(a) or exclusion(b)
    if not reason and controls(a, varying) != controls(b, varying):
        x, y = _control_fields(a, varying), _control_fields(b, varying)
        changed = sorted(k for k in x.keys() | y.keys() if k not in x or k not in y or token(x[k]) != token(y[k]))
        reason = "Differing controls " + ", ".join(changed)
    first, second = level(a, factor), level(b, factor)
    if not reason and factor == "augmentation_method" and a["experiment_mode"] == stats.ORIGINAL:
        reason = "No augmentation method applied to original-only training"
    if not reason and factor == "augmentation":
        if all(type(row.get("n_samples_train")) is int for row in (a, b)):
            # The largest feasible original count maximizes both allocation ceilings.
            # A capped synthetic pool may contribute fewer than the requested rows.
            original = min(
                int(row["n_samples_train"]) - int(row["experiment_mode"] != stats.ORIGINAL) for row in (a, b)
            )
            for row in (a, b):
                if row["experiment_mode"] == stats.ORIGINAL:
                    valid = original == row["n_samples_train"]
                else:
                    valid = original > 0 and training_count_matches(original, row)
                if not valid:
                    reason = "Augmented training count is inconsistent with the original population and requested ratio"
                    break
    if not reason and (not first or not second or first == second):
        reason = "No distinct observed levels"
    if reason:
        return Contrast(factor, left.identity, right.identity, "D", reason, {})
    gap = _contrast_gap(a, b, factor)
    grade = "B" if gap else "A"
    if gap:
        reason = f"Metadata match only. {gap}"
        if strict:
            return Contrast(
                factor, left.identity, right.identity, grade, f"Strict mode excludes this pair. {reason}", {}
            )
    else:
        reason = f"Matched {factor} contrast with verified source, split, task, seed, counts and settings"
        for detail in dict.fromkeys(stats.text(row.get("_run_reason")) for row in (a, b)):
            if detail:
                reason += f". {detail}"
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
