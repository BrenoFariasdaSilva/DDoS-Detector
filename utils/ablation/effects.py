"""Derive secondary evidence only from explicitly recorded measurements."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import combinations
from statistics import mean, stdev
from typing import Any

from utils.stacking.statistics_analysis import metric_value, repeated_groups
from utils.stacking.statistics_identity import observation_variant, token
from utils.stacking.statistics_summary import finite_number

from .interaction_index import InteractionIndex
from .observations import CONTEXT, Result, SCORES
from .readers import Artifact

Record = dict[str, Any]


def members(value: Any) -> set[str]:
    """Accept explicit sets only, never infer composition from estimator names."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return set()
    if isinstance(value, list) and all(isinstance(name, str) and name for name in value):
        return set(value)
    return set()


def class_scores(row: Record) -> dict[str, float]:
    """Require unique class identities and measured scores."""
    values = row.get("per_class_f1_scores")
    scores: dict[str, float] = {}
    if isinstance(values, list):
        for entry in values:
            if not isinstance(entry, dict) or entry.get("class_label") is None:
                return {}
            label = str(entry["class_label"])
            if label in scores:
                return {}
            score = metric_value(entry, "f1_score")
            if score is not None:
                scores[label] = score
    return scores


def interactions(edges: list[Record] | InteractionIndex, limit: int) -> Iterator[Record]:
    """Require all four controlled edges and identical directed factor levels."""
    groups: Iterable[tuple[str, list[Record]]]
    if isinstance(edges, InteractionIndex):
        groups = edges.groups()
        find = edges.get
    else:
        outgoing: dict[str, list[Record]] = defaultdict(list)
        lookup: dict[tuple, Record] = {}
        for edge in edges:
            outgoing[edge["reference"]].append(edge)
            lookup[edge["reference"], edge["factor"], edge["before"], edge["after"]] = edge
        groups = outgoing.items()

        def find_edge(key: tuple) -> Record | None:
            return lookup.get(key)

        find = find_edge
    attempts = 0
    for start, pairs in groups:
        for x, y in combinations(pairs, 2):
            attempts += 1
            if attempts > limit:
                raise ValueError("Interaction budget exceeded. Narrow the selection.")
            if x["factor"] == y["factor"]:
                continue
            xy = find((x["candidate"], y["factor"], y["before"], y["after"]))
            yx = find((y["candidate"], x["factor"], x["before"], x["after"]))
            if not xy or not yx or xy["candidate"] != yx["candidate"]:
                continue
            corners = [start, x["candidate"], y["candidate"], xy["candidate"]]
            if len(set(corners)) != 4:
                continue
            common = set.intersection(*(set(e["deltas"]) for e in (x, y, xy, yx)))
            if common:
                yield dict(
                    dataset=x["dataset"],
                    run=x["run"],
                    corners=corners,
                    factors=[x["factor"], y["factor"]],
                    levels=[[e["before"], e["after"]] for e in (x, y)],
                    grade=max(e["grade"] for e in (x, y, xy, yx)),
                    deltas={key: xy["deltas"][key] - y["deltas"][key] for key in sorted(common)},
                )


def histories(artifacts: Iterable[Artifact]) -> Iterator[tuple[str, Record]]:
    """Expose observed optimization objectives and generator steps as descriptive trajectories."""
    for a in artifacts:
        if a.kind not in {"trial", "generator_history"}:
            continue
        for number, row in a.records:
            source = dict(dataset=a.dataset, source=a.source, record=number, digest=a.digest)
            if a.kind == "trial" and isinstance(row.get("metrics"), dict):
                index = finite_number(row.get("index"))
                if index is not None and index.is_integer() and index >= 0 and row.get("experiment"):
                    for name, value in row["metrics"].items():
                        score = finite_number(value)
                        if score is not None:
                            yield "optimization_convergence", dict(
                                **source, series=row["experiment"], step=int(index), metric=name, value=score
                            )
            if a.kind == "generator_history" and isinstance(row.get("steps"), list):
                steps = row["steps"]
                for name, series in row.items():
                    if name == "steps" or not isinstance(series, list) or len(series) != len(steps):
                        continue
                    points = [
                        (x, y)
                        for step, value in zip(steps, series, strict=True)
                        if (x := finite_number(step)) is not None and (y := finite_number(value)) is not None
                    ]
                    if points:
                        yield "generator_convergence", dict(**source, series=a.source, metric=name, points=points)


def _population(row: Record, *, repeat: bool = False) -> str:
    """Preserve population evidence when comparing configurations or repeated runs."""
    fields = set(CONTEXT) | {key for key in row if key.endswith(("_sha256", "_hash"))}
    fields.update(("cache_family", "attack_types_combined"))
    if repeat:
        fields.discard("experiment_run")
        fields.update(("cache_identity", "model", "n_samples_train"))
    else:
        fields.add("Hardware")
        fields.difference_update(
            (
                "n_features",
                "classifier_type",
                "feature_selection_enabled",
                "hyperparameters_enabled",
                "data_augmentation_enabled",
                "augmentation_method",
                "augmentation_allocation",
                "architecture",
                "feature_groups",
                "base_classifiers",
            )
        )
    return token({key: row.get(key) for key in fields})


def stability(results: list[Result]) -> Iterator[Record]:
    """Compute within-configuration variation across recorded logical runs."""
    rows = [dict(r.row, identity=r.identity) for r in results if r.row.get("experiment_run")]
    for row in rows:
        row["cache_family"] = token([_population(row, repeat=True), observation_variant(row)])
    counts = Counter((r["cache_family"], r["experiment_run"]) for r in rows)
    rows = [r for r in rows if counts[r["cache_family"], r["experiment_run"]] == 1]
    for group in repeated_groups(rows).values():
        records = list(group["run_rows"].values())
        for metric in SCORES:
            valid = [r for r in records if r[metric] is not None]
            if len(valid) < 2 or (
                metric.endswith("_s") and (not valid[0]["Hardware"] or len({r["Hardware"] for r in valid}) != 1)
            ):
                continue
            values = [r[metric] for r in valid]
            yield dict(
                dataset=valid[0]["dataset"],
                metric=metric,
                observations=[r["identity"] for r in valid],
                count=len(valid),
                mean=mean(values),
                standard_deviation=stdev(values),
            )


def pareto(results: list[Result], score: str, cost: str) -> Iterator[Record]:
    """Maximize score and minimize cost within the same evaluated population and system."""
    groups: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for result in results:
        row = result.row
        if not row["Hardware"] or row.get(score) is None or row.get(cost) is None:
            continue
        key = _population(row)
        groups[key].append((row[cost], -row[score], result.identity))
    for key, points in groups.items():
        if len(points) < 2:
            continue
        best = float("-inf")
        last = None
        for elapsed, negative, identity in sorted(points):
            efficient = -negative > best or last == (elapsed, negative)
            if -negative > best:
                best = -negative
                last = (elapsed, negative)
            yield dict(
                cohort=key,
                identity=identity,
                score=score,
                cost=cost,
                value=-negative,
                resource=elapsed,
                efficient=efficient,
            )
