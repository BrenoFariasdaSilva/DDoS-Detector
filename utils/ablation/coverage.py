"""Report observed evidence, explicit plan coverage and unplanned comparison gaps."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import PurePosixPath

import pandas as pd

from Dashboards.research.coverage import coverage
from utils.stacking.statistics_analysis import text
from utils.stacking.statistics_identity import token

from .effects import Record, class_scores
from .observations import Audit, Result, SCORES
from .readers import Artifact
from .studies import Analysis

DIMENSIONS = (
    "experiment_run",
    "feature_set",
    "model",
    "model_name",
    "classifier_type",
    "hyperparameter_mode",
    "augmentation_ratio",
    "augmentation_method",
    "execution_mode",
    "experiment_mode",
    "task",
    "Hardware",
    "evaluation_population",
    "n_features",
    "n_samples_train",
    "n_samples_test",
    "cv_method",
)


def _plan(artifact: Artifact, payload: Record) -> list[Record]:
    """Validate the producer scope and delegate record validity to the existing plan contract."""
    if payload.get("plan_kind") != "runtime_stacking_plan" or payload.get("schema_version") != 1:
        raise ValueError("Unsupported plan")
    mode = payload.get("execution_mode")
    if mode not in ("combined_files", "separate_files"):
        raise ValueError("Invalid plan mode")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Missing plan records")
    declared = coverage(records, pd.DataFrame()).to_dict("records")
    scope = PurePosixPath(artifact.dataset.split("!/")[-1]).parts
    reference = payload.get("dataset_reference")
    filename = None
    if reference:
        recorded = PurePosixPath(str(reference).replace(chr(92), "/")).parts
        if mode == "separate_files" and recorded:
            filename = recorded[-1]
            recorded = recorded[:-1]
        if recorded and recorded[0] == "Datasets":
            recorded = recorded[1:]
        if not recorded or not scope or scope[-len(recorded) :] != recorded:
            raise ValueError("Dataset reference mismatch")
    for item, task in zip(declared, records, strict=True):
        if (
            item["cache_family"] != payload.get("cache_family")
            or item["experiment_run"] != payload.get("experiment_run")
            or json.loads(item["cache_identity"])[0] != mode
            or type(task.get("skip")) is not bool
        ):
            raise ValueError("Inconsistent plan scope")
        item.update(
            dataset=artifact.dataset,
            filename=filename,
            plan=artifact.source,
            skip=task["skip"],
            resource_pending=task.get("resource_pending", False),
        )
    return declared


def inventory(
    dataset: str, results: list[Result], artifacts: Iterable[Artifact], audit: list[Audit], analysis: Analysis
) -> dict[str, list[Record]]:
    """Count only the selected dataset. A missing pair never proves a scheduled task."""
    dimensions: Counter[tuple[str, str]] = Counter()
    metrics: Counter[tuple[str, str]] = Counter()
    observed: dict[tuple, list[Result]] = defaultdict(list)
    planned: dict[tuple, list[Record]] = defaultdict(list)
    sources = []
    invalid = []
    selected = {item.identity: item for item in results if item.origins[0].dataset == dataset}
    for item in selected.values():
        row = item.row
        for field in DIMENSIONS:
            if value := text(row.get(field)):
                dimensions[field, value] += 1
        for label in class_scores(row):
            dimensions["class", label] += 1
        for metric in SCORES:
            metrics[metric, "available" if row[metric] is not None else "missing"] += 1
        observed[row["cache_family"], row["experiment_run"], row["cache_identity"]].append(item)
    for artifact in artifacts:
        if artifact.dataset != dataset:
            continue
        sources.append(
            dict(
                source=artifact.source,
                digest=artifact.digest,
                kind=artifact.kind,
                records=len(artifact.records),
                errors=list(artifact.errors),
                **({"run_evidence": artifact.run_evidence["fingerprint"]} if artifact.run_evidence else {}),
            )
        )
        if artifact.kind != "plan" or artifact.errors:
            continue
        for _, payload in artifact.records:
            try:
                for task in _plan(artifact, payload):
                    key = (token([dataset, task["cache_family"]]), task["experiment_run"], task["cache_identity"])
                    planned[key].append(task)
            except (ValueError, TypeError, KeyError, IndexError, RecursionError) as error:
                invalid.append(dict(source=artifact.source, reason=str(error)))
    rows = []
    missing = []
    scopes = {key[:2] for key in planned}
    for key in sorted(observed.keys() | planned.keys(), key=str):
        items = observed.get(key, [])
        tasks = planned.get(key, [])
        task = tasks[0] if len(tasks) == 1 else {}
        if len(tasks) > 1:
            status = "ambiguous_plan"
        elif not tasks:
            status = "out_of_plan" if key[:2] in scopes else "unknown_completion"
        elif task["skip"]:
            status = "planner_skipped"
        elif task["resource_pending"]:
            status = "resource_pending"
        elif not items:
            status = "planned_not_observed"
        elif len(items) > 1:
            status = "ambiguous_observation"
        elif (
            task["filename"]
            and PurePosixPath(str(items[0].row.get("dataset", "")).replace(chr(92), "/")).name != task["filename"]
        ):
            status = "source_mismatch"
        elif items[0].row["weighted_f1_score"] is None:
            status = "missing_metric"
        else:
            status = "completed"
        levels = json.loads(key[2])
        entry = dict(
            dataset=dataset,
            run=key[1],
            family=key[0],
            cache_identity=key[2],
            classifier=levels[7],
            feature_set=levels[6],
            hyperparameter_mode=levels[5],
            augmentation_ratio=levels[3],
            plan=task.get("plan"),
            status=status,
            observations=[item.identity for item in items],
        )
        rows.append(entry)
        if status in {"planned_not_observed", "resource_pending", "missing_metric"}:
            missing.append(dict(entry, expected_from_plan=True))
    exclusions = []
    for pair in analysis.rejected:
        if pair.reference not in selected:
            continue
        row = selected[pair.reference].row
        gap = dict(
            dataset=dataset,
            reference=pair.reference,
            candidate=pair.candidate,
            run=row["experiment_run"],
            classifier=row["model_name"],
            feature_set=row.get("feature_set"),
            augmentation_ratio=row.get("augmentation_ratio"),
            hyperparameter_mode=row.get("hyperparameter_mode"),
            factor=pair.factor,
            grade=pair.grade,
            reason=pair.reason,
        )
        if pair.grade == "E":
            missing.append(dict(gap, expected_from_plan=None))
        else:
            exclusions.append(gap)
    summaries = []
    for family, run in sorted(scopes, key=str):
        counts = Counter(entry["status"] for entry in rows if entry["family"] == family and entry["run"] == run)
        eligible = sum(counts.values()) - counts["planner_skipped"] - counts["out_of_plan"]
        fraction = counts["completed"] / eligible if eligible and not counts["ambiguous_plan"] else None
        summaries.append(
            dict(
                family=family,
                run=run,
                eligible=eligible,
                completed=counts["completed"],
                skipped=counts["planner_skipped"],
                coverage=fraction,
                status="unknown" if fraction is None else "complete" if fraction == 1 else "partial",
            )
        )

    def belongs(entry: Record) -> bool:
        if "means" in entry:
            return dataset in entry["means"]
        if "identity" in entry:
            return entry["identity"] in selected
        if "observations" in entry:
            return any(key in selected for key in entry["observations"])
        return entry.get("dataset") == dataset

    return {
        "Run_Coverage": summaries,
        "Source_Files": sources,
        "Experimental_Dimensions": [dict(dimension=k, value=v, count=n) for (k, v), n in sorted(dimensions.items())],
        "Metric_Availability": [
            dict(metric=k, available=metrics[k, "available"], missing=metrics[k, "missing"]) for k in SCORES
        ],
        "Study_Availability": [
            dict(study=k, status="available" if any(map(belongs, v)) else "insufficient evidence")
            for k, v in analysis.tables.items()
        ],
        "Experiment_Coverage": rows,
        "Missing_Experiments": missing,
        "Excluded_Comparisons": exclusions,
        "Plan_Errors": invalid,
        "Observation_Audit": [
            dict(identity=a.identity, status=a.status, reason=a.reason, origins=[vars(o) for o in a.origins])
            for a in audit
            if any(o.dataset == dataset for o in a.origins)
        ],
    }
