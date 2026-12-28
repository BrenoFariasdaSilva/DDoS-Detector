"""Run only studies supported by the observed experimental design."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from statistics import mean

from utils.stacking.statistics_identity import token
from utils.stacking.statistics_summary import finite_number

from .effects import Record, class_scores, histories, interactions, members, pareto, stability
from .matching import FACTORS, Contrast, compare, exclusion, level, match
from .observations import Result
from .readers import Artifact

STUDIES = (
    "feature_selection",
    "feature_extraction",
    "augmentation",
    "augmentation_ratios",
    "augmentation_methods",
    "hyperparameters",
    "classifiers",
    "stacking",
    "ensemble_composition",
    "feature_groups",
    "deep_learning",
    "interactions",
    "computational_efficiency",
    "stability",
    "per_class",
    "cross_dataset",
    "optimization_convergence",
    "generator_convergence",
    "feature_reduction",
    "pareto",
    "pipeline_components",
    "xai_agreement",
)
BY_FACTOR = dict(
    zip(
        FACTORS,
        (
            "feature_selection",
            "augmentation",
            "hyperparameters",
            "classifiers",
            "augmentation_methods",
            "deep_learning",
            "ensemble_composition",
            "feature_groups",
        ),
        strict=True,
    )
)


@dataclass
class Analysis:
    """Store evidence by study with explicit missingness and excluded comparisons."""

    tables: dict[str, list[Record]]
    rejected: list[Contrast]

    @property
    def availability(self) -> dict[str, str]:
        """Report absence of evidence without claiming an experiment was planned."""
        return {name: "available" if rows else "insufficient evidence" for name, rows in self.tables.items()}


def _categories(pair: Contrast, left: Record, right: Record) -> list[str]:
    factor = pair.factor
    study = BY_FACTOR[factor]
    a, b = level(left, factor), level(right, factor)
    if factor == "augmentation" and min(float(a), float(b)) > 0:
        return ["augmentation_ratios"]
    if factor == "feature" and any("pca" in x.casefold() or "autoencoder" in x.casefold() for x in (a, b)):
        study = "feature_extraction"
    if factor == "classifier" and {left["classifier_type"], right["classifier_type"]} == {"Individual", "Stacking"}:
        study = "stacking"
    if factor in {"base_classifiers", "feature_groups"}:
        before, after = members(left.get(factor)), members(right.get(factor))
        if not before or not after or len(before ^ after) != 1:
            return []
    names = [study]
    if (
        (factor == "augmentation" and min(float(a), float(b)) == 0)
        or (factor == "feature" and "Full Features" in {a, b})
        or (factor == "hp" and {a, b} == {"default", "optimized"})
        or study == "stacking"
    ):
        names.append("pipeline_components")
    return names


def analyze(
    observations: Iterable[Result],
    artifacts: Iterable[Artifact] = (),
    *,
    selected: Iterable[str] = (),
    references: Mapping[str, str] | None = None,
    strict: bool = False,
    limit: int = 500_000,
) -> Analysis:
    """Collect study evidence and retain missing or ineligible contrasts separately."""
    names = tuple(selected) or STUDIES
    if set(names) - set(STUDIES):
        raise ValueError("Unknown study")
    tables: dict[str, list[Record]] = {name: [] for name in names}
    rejected: list[Contrast] = []
    index = {r.identity: r for r in observations}
    edges = []
    components = []
    importance: dict[tuple[str, str, str], float] = {}
    for artifact in artifacts:
        if artifact.kind == "importance":
            for _, values in artifact.records:
                score = finite_number(values.get("importance", values.get("mean_abs_shap")))
                if score is not None and values.get("observation_identity") and values.get("feature_group"):
                    importance[artifact.dataset, str(values["observation_identity"]), str(values["feature_group"])] = (
                        score
                    )
        if (
            artifact.kind == "trial"
            and "optimization_convergence" in tables
            or (artifact.kind == "generator_history" and "generator_convergence" in tables)
        ):
            for name, point in histories([artifact]):
                tables[name].append(point)
    for factor in FACTORS:
        if not (
            set(names)
            & {
                BY_FACTOR[factor],
                "interactions",
                "computational_efficiency",
                "pipeline_components",
                "per_class",
                "cross_dataset",
                "stacking",
                "feature_extraction",
                "feature_reduction",
                "augmentation_ratios",
                "xai_agreement",
            }
        ):
            continue
        for pair in match(index.values(), factor, reference=(references or {}).get(factor), strict=strict, limit=limit):
            if not pair.candidate or pair.grade not in ({"A"} if strict else {"A", "B"}):
                rejected.append(pair)
                continue
            a, b = index[pair.reference], index[pair.candidate]
            left, right = a.row, b.row
            if not (references or {}).get(factor) and (
                (
                    factor in {"base_classifiers", "feature_groups"}
                    and len(members(left.get(factor))) < len(members(right.get(factor)))
                )
                or (
                    factor == "classifier"
                    and left["classifier_type"] == "Stacking"
                    and right["classifier_type"] == "Individual"
                )
            ):
                a, b = b, a
                left, right = right, left
                pair = compare(a, b, factor, strict=strict)
            categories = _categories(pair, left, right)
            if not categories:
                continue
            entry = dict(
                dataset=a.origins[0].dataset,
                run=left["experiment_run"],
                factor=factor,
                reference=a.identity,
                candidate=b.identity,
                before=level(left, factor),
                after=level(right, factor),
                grade=pair.grade,
                deltas=pair.deltas,
                reason=pair.reason,
            )
            if "per_class" in tables:
                x, y = class_scores(left), class_scores(right)
                for label in sorted(x.keys() & y.keys()):
                    tables["per_class"].append({**entry, "label": label, "deltas": {"f1_score": y[label] - x[label]}})
            if not pair.deltas:
                continue
            if "pipeline_components" in categories:
                components.append(entry)
            for name in categories:
                if name in tables:
                    tables[name].append(entry)
            edges.append(entry)
            if len(edges) > limit:
                raise ValueError("Study comparison budget exceeded")
            if "computational_efficiency" in tables and any(k.endswith("_s") for k in pair.deltas):
                tables["computational_efficiency"].append(entry)
            if (
                factor == "feature"
                and "feature_reduction" in tables
                and left.get("n_features")
                and right.get("n_features")
            ):
                tables["feature_reduction"].append(dict(entry, reduction=1 - right["n_features"] / left["n_features"]))
            if factor == "feature_groups" and "xai_agreement" in tables:
                removed = members(left[factor]) - members(right[factor])
                if removed:
                    group = removed.pop()
                    weight = importance.get((entry["dataset"], a.identity, group))
                    if weight is not None:
                        tables["xai_agreement"].append(dict(entry, group=group, importance=weight))
    eligible = [item for item in index.values() if not exclusion(item.row)]
    if "interactions" in tables:
        tables["interactions"].extend(interactions(edges, limit))
    if "stability" in tables:
        tables["stability"].extend(stability(eligible))
    if "pareto" in tables:
        for measure in ("macro_f1_score", "weighted_f1_score", "accuracy"):
            for cost in ("training_time_s", "inference_time_s"):
                tables["pareto"].extend(pareto(eligible, measure, cost))
    if "cross_dataset" in tables:
        tables["cross_dataset"] = cross_dataset(components, index)
    return Analysis(tables, rejected)


def cross_dataset(edges: Iterable[Record], observations: Mapping[str, Result]) -> list[Record]:
    """Report dataset means for shared designs without pooling observations or assuming independence."""
    groups: dict[tuple, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    for edge in edges:
        row = observations[edge["reference"]].row
        if not row.get("task"):
            continue
        for metric, delta in edge["deltas"].items():
            if metric.endswith("_s"):
                continue
            endpoints = tuple(
                token(
                    {
                        key: observations[edge[side]].row.get(key)
                        for key in (
                            "model",
                            "model_name",
                            "classifier_type",
                            "feature_set",
                            "hyperparameter_mode",
                            "hyperparameters",
                            "augmentation_method",
                            "augmentation_allocation",
                            "evaluation_population",
                            "architecture",
                            "base_classifiers",
                            "experiment_mode",
                            "task",
                            "classes",
                            "label_mapping",
                            "class_label_mapping",
                            "attack_types_combined",
                        )
                    }
                )
                for side in ("reference", "candidate")
            )
            key = (
                endpoints,
                row["task"],
                row["execution_mode"],
                row["cv_method"],
                row["model_name"],
                row["feature_set"],
                row["hyperparameter_mode"],
                row["augmentation_ratio"],
                edge["factor"],
                edge["before"],
                edge["after"],
                edge["grade"],
                metric,
            )
            groups[key][edge["dataset"]].append(
                dict(reference=edge["reference"], candidate=edge["candidate"], run=edge["run"], delta=delta)
            )
    return [
        dict(
            design=key,
            metric=key[-1],
            grade=key[-2],
            factor=key[-5],
            before=key[-4],
            after=key[-3],
            means={k: mean(pair["delta"] for pair in v) for k, v in by_source.items()},
            sample_counts={k: len(v) for k, v in by_source.items()},
            pairs=dict(by_source),
        )
        for key, by_source in groups.items()
        if len(by_source) > 1
    ]
