"""Report observed evidence, explicit plan coverage and unplanned comparison gaps."""

from collections import Counter
from collections.abc import Iterable

from utils.stacking.statistics_analysis import text

from .effects import Record, class_scores
from .metric_recovery import metric_audit
from .observations import Audit, Result, SCORES
from .plan_coverage import reconcile_plans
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


def inventory(
    dataset: str,
    results: list[Result],
    artifacts: Iterable[Artifact],
    audit: list[Audit],
    analysis: Analysis,
    *,
    plans: bool = True,
) -> dict[str, list[Record]]:
    """Count only the selected dataset. A missing pair never proves a scheduled task."""
    dimensions: Counter[tuple[str, str]] = Counter()
    metrics: Counter[tuple[str, str]] = Counter()
    sources = []
    scoped = []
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
        if plans or (
            artifact.kind not in ("plan", "event")
            and not artifact.source.endswith((".plan_meta.json", ".lifecycle_meta.json"))
        ):
            scoped.append(artifact)
    summaries, rows, missing, invalid = reconcile_plans(dataset, selected, scoped, audit)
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
        "Metric_Audit": metric_audit(list(selected.values())),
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
