"""Reconcile overlapping evidence while preserving measurement and source identity."""

import json
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from pathlib import Path

from utils.stacking.cache_schema import parse_cache_flag
from utils.stacking.statistics_analysis import METRICS, metric_value, text
from utils.stacking.statistics_cache import parse_logical_run_filename
from utils.stacking.statistics_identity import observation_variant, persisted_value, token
from utils.stacking.statistics_summary import AGGREGATED_METRICS

from .readers import Artifact

ALIASES = {name: alias for name, _, _, alias in AGGREGATED_METRICS if alias}
SCORES = (*METRICS, "balanced_accuracy", "macro_precision", "macro_recall")
TIMING_CONTEXT = ("Hardware", "operating_system", "thread_count", "accelerator", "timing_scope")
LABELS = ("classes", "label_mapping", "class_label_mapping", "attack_types_combined")
OUTCOME_FIELDS = (
    "evaluation_protocol",
    "evaluation_method",
    "scoring",
    "metric_definitions",
    "metric_average",
    "average",
    "averaging",
    "zero_division",
    "positive_label",
    "threshold",
)
CONTEXT = (
    "dataset",
    "experiment_run",
    "execution_mode",
    "cv_method",
    "n_samples_test",
    "n_features",
    "task",
    "classifier_type",
    "partition_identity",
    "test_indices_sha256",
    "test_population_sha256",
    "dataset_sha256",
    "label_mapping",
    "class_label_mapping",
    "classes",
    "feature_selection_enabled",
    "hyperparameters_enabled",
    "data_augmentation_enabled",
    "split_id",
    "test_partition_id",
    "train_partition_id",
    "seed",
    "random_state",
    "augmentation_method",
    "augmentation_allocation",
    "architecture",
    "feature_groups",
    "base_classifiers",
    "evaluation_population",
    "train_test_split",
)


@dataclass(frozen=True)
class Origin:
    """Locate a logical record in its exact input snapshot."""

    dataset: str
    source: str
    digest: str
    number: int
    role: str
    experiment_id: str
    schema: str
    hardware: str


@dataclass(frozen=True)
class Audit:
    """Explain the disposition of sources sharing a scientific identity."""

    identity: str
    status: str
    origins: tuple[Origin, ...]
    reason: str


@dataclass(frozen=True)
class Result:
    """Retain the original context alongside normalized measurements and provenance."""

    identity: str
    row: dict[str, Any]
    origins: tuple[Origin, ...]


def verified_terms(row: dict[str, Any]) -> bool:
    """Require nonempty, distinct feature names and a meaningful complete class vocabulary."""

    def distinct(values: Any, minimum: int) -> bool:
        if not isinstance(values, list) or len(values) < minimum:
            return False
        if not all(
            type(v) in (str, int, float) and str(v).strip() and (type(v) is not float or math.isfinite(v))
            for v in values
        ):
            return False
        return len({str(v).strip() for v in values}) == len(values)

    features = persisted_value(row, "features_list")
    if not distinct(features, 1) or row.get("n_features") not in (None, "", len(features)):
        return False
    present = False
    for key in LABELS:
        labels = persisted_value(row, key)
        if labels is None or (
            key == "attack_types_combined" and labels == [] and row.get("execution_mode") == "separate_files"
        ):
            continue
        if isinstance(labels, dict):
            if not distinct(list(labels), 2) or not distinct(list(labels.values()), 2):
                return False
        elif not distinct(labels, 2):
            return False
        present = True
    return present


def _parse(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _namespace(artifact: Artifact) -> tuple[str, ...]:
    return tuple(part for part in Path(artifact.source).parts[:-1] if part.startswith("Target-v1-"))


def scoped_family(artifact: Artifact, family: str) -> str:
    """Keep the producer's target namespace while retaining legacy family fingerprints."""
    return token([artifact.dataset, family, *_namespace(artifact)])


def _normalize(artifact: Artifact, number: int, raw: dict[str, Any], origin: Origin) -> Result:
    private = {
        "_target_namespace_hash",
        "_run_status",
        "_run_reason",
        "_invalid_metrics",
        "_metric_evidence",
        "derived_metrics",
    }
    row = {k: v for k, v in raw.items() if k not in private}
    stage = artifact.kind == "evaluation"
    filename = Path(artifact.source).name
    parsed = parse_logical_run_filename(filename) if not stage else None
    run = text(row.get("experiment_run"))
    if run and (not run.isascii() or not run.isdecimal() or int(run) < 1):
        raise ValueError("Invalid run")
    if parsed and run and int(run) != parsed[1]:
        raise ValueError("Run contradicts filename")
    row["experiment_run"] = int(run) if run else parsed[1] if parsed else None
    row["Hardware"] = text(raw.get("Hardware")) or text(raw.get("hardware"))
    row["model_name"] = text(raw.get("model_name")) or text(raw.get("model")) or text(raw.get("classifier"))
    if not row["model_name"]:
        raise ValueError("Missing model")
    value: Any
    for name in ("n_features", "n_samples_train", "n_samples_test"):
        value = text(raw.get(name))
        if value:
            count = float(value)
            if not count.is_integer() or count <= 0:
                raise ValueError(f"Invalid {name}")
            row[name] = int(count)
    weighted_test = stage and raw.get("tool") in ("PCA", "RFE", "Genetic Algorithm", "Extra Trees")
    invalid = []
    for metric in SCORES:
        value = raw.get(metric)
        if not text(value) and metric in ALIASES and not stage:
            value = raw.get(ALIASES[metric])
        if stage and not text(value):
            value = raw.get("test_" + metric)
        if weighted_test and not text(value) and metric in ALIASES:
            value = raw.get("test_" + ALIASES[metric])
        row[metric] = metric_value({metric: value}, metric)
        if text(value) and row[metric] is None:
            invalid.append(metric)
    if invalid:
        row["_invalid_metrics"] = tuple(invalid)
    attacks = _parse(raw.get("attack_types_combined"))
    scope = json.dumps(sorted(map(str, attacks))) if isinstance(attacks, list) else text(attacks)
    ratio = text(raw.get("augmentation_ratio"))
    if ratio:
        amount = float(ratio)
        if not math.isfinite(amount) or amount < 0 or (raw.get("experiment_mode") == "original_only" and amount):
            raise ValueError("Invalid augmentation ratio")
        row["augmentation_ratio"] = amount
        ratio = str(amount)
    mode = text(raw.get("hyperparameter_mode"))
    hp = {"Default Hyperparameters": "default", "Optimized Hyperparameters": "optimized"}.get(mode, mode)
    for flag in ("feature_selection_enabled", "hyperparameters_enabled", "data_augmentation_enabled"):
        if text(row.get(flag)):
            row[flag] = parse_cache_flag(row[flag])
            if row[flag] is None:
                raise ValueError(f"Invalid {flag}")
        else:
            row[flag] = None
    enabled = row["hyperparameters_enabled"]
    if enabled is not None and hp in ("default", "optimized") and enabled != (hp == "optimized"):
        raise ValueError("Hyperparameter mode contradicts flag")
    augmented = row["data_augmentation_enabled"]
    if augmented is not None and ratio and augmented != (float(ratio) > 0):
        raise ValueError("Augmentation ratio contradicts flag")
    if row["feature_selection_enabled"] and row.get("feature_set") == "Full Features":
        raise ValueError("Full feature set contradicts selection flag")
    identity = [
        text(row.get("execution_mode")),
        text(row.get("data_source")),
        text(row.get("experiment_mode")),
        ratio,
        scope,
        hp,
        text(row.get("feature_set")),
        row["model_name"],
    ]
    row["cache_identity"] = json.dumps(identity)
    family = parsed[0] if parsed and artifact.kind == "cache" else "export"
    row["cache_family"] = scoped_family(artifact, family)
    if namespace := _namespace(artifact):
        row["_target_namespace_hash"] = token(namespace)
    row["evidence_role"] = artifact.kind
    scores = raw.get("per_class_f1_scores")
    row["per_class_f1_scores"] = _parse(scores) if text(scores) else None
    context = {name: row.get(name) for name in CONTEXT}
    context.update({k: row[k] for k in OUTCOME_FIELDS if k in row})
    context.update({k: v for k, v in row.items() if k.endswith(("_sha256", "_hash"))})
    for field in ("random_seed", "split_seed", "n_samples_train"):
        if text(row.get(field)):
            context[field] = row[field]
    if text(row.get("provenance_attempt_id")):
        context["attempt"] = text(row["provenance_attempt_id"])
    if stage:
        context.update(tool=row.get("tool"), timestamp=row.get("timestamp"), source=filename)
    if row["experiment_run"] is None:
        context.update(unpaired_source=artifact.source, record=number)
    variant = observation_variant(row) if row["experiment_run"] else token(raw)
    key = token([artifact.dataset, identity, context, variant])
    return Result(key, row, (origin,))


def _differences(items: list[Result]) -> list[str]:
    differences = []
    for name in (*SCORES, "per_class_f1_scores"):
        values = [item.row[name] for item in items if item.row[name] is not None]
        if not values:
            continue
        if name == "per_class_f1_scores":
            different = any(value != values[0] for value in values)
        else:
            different = any(not math.isclose(value, values[0], rel_tol=1e-12, abs_tol=1e-14) for value in values)
        if different:
            differences.append(name)
    return differences


def reconcile(artifacts: Iterable[Artifact], *, prefer_cache: bool = True) -> tuple[list[Result], list[Audit]]:
    """Deduplicate by dataset and scientific context, excluding unresolved measurement conflicts."""
    from .indexed import Candidates
    from .storage import CURRENT

    store = CURRENT.get()
    indexed = Candidates(store) if store is not None else None
    groups: dict[str, list[Result]] = defaultdict(list)
    audit: list[Audit] = []
    for artifact in artifacts:
        if artifact.kind not in {"cache", "consolidated", "evaluation"}:
            continue
        for number, raw in artifact.records:
            origin = Origin(
                artifact.dataset,
                artifact.source,
                artifact.digest,
                number,
                artifact.kind,
                text(raw.get("experiment_id")),
                text(raw.get("cache_schema_version")),
                text(raw.get("Hardware") or raw.get("hardware")),
            )
            if artifact.kind == "evaluation" and text(raw.get("run_index")) == "ranked":
                audit.append(Audit("", "feature_evidence", (origin,), "Feature ranking row"))
                continue
            try:
                result = _normalize(artifact, number, raw, origin)
            except (TypeError, ValueError, OverflowError, RecursionError) as error:
                audit.append(Audit("", "invalid", (origin,), str(error)))
                continue
            if indexed is None:
                groups[result.identity].append(result)
            else:
                indexed.add(result)
    observations = []
    for key, items in (sorted(groups.items()) if indexed is None else indexed.groups()):
        items.sort(
            key=lambda item: (
                item.origins[0].role != ("cache" if prefer_cache else "consolidated"),
                item.origins[0].source,
                item.origins[0].number,
            )
        )
        origins = tuple(item.origins[0] for item in items)
        families = {item.row["cache_family"] for item in items if item.origins[0].role == "cache"}
        if len(families) > 1:
            audit.append(Audit(key, "ambiguous", origins, "Multiple logical cache families"))
            continue
        differences = _differences(items)
        if differences:
            audit.append(Audit(key, "conflict", origins, ", ".join(differences)))
            if any(not name.endswith("_s") for name in differences):
                continue
        row = dict(items[0].row)
        invalid = {name for item in items for name in item.row.get("_invalid_metrics", ())}
        if invalid:
            row["_invalid_metrics"] = tuple(sorted(invalid))
        # Retain local measurements while recording which timings lack a common provenance.
        context = (*TIMING_CONTEXT, "concurrent_workload", "n_samples_train", "n_samples_test")
        row["_incompatible_timings"] = tuple(
            name
            for name in SCORES
            if name.endswith("_s")
            and any(
                item.row[name] is not None and any(item.row.get(k) != row.get(k) for k in context) for item in items[1:]
            )
        )
        if families:
            row["cache_family"] = next(iter(families))
        if len(items) > 1:
            if not differences:
                audit.append(Audit(key, "duplicate", origins, "Overlapping source records"))
            for name in (*SCORES, "per_class_f1_scores"):
                if name in differences or (name.endswith("_s") and len({origin.hardware for origin in origins}) > 1):
                    row[name] = None
                    continue
                if row[name] is None:
                    row[name] = next((item.row[name] for item in items if item.row[name] is not None), None)
        observations.append(Result(key, row, origins))
    if indexed is not None:
        indexed.finish(observations, audit)
    return observations, sorted(
        audit, key=lambda entry: (entry.identity, entry.origins[0].source, entry.origins[0].number)
    )
