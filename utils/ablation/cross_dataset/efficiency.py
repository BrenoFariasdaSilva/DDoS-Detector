"""Evaluate matched historical costs separately from ablation resource use."""

from collections import defaultdict
from math import isfinite
from statistics import mean

from utils.stacking.statistics_analysis import DIRECTIONS, metric_value
from utils.stacking.statistics_identity import token

from ..effects import Record
from ..observations import Result, TIMING_CONTEXT

COST = "CD11_Computational_Efficiency"
FRONT = "CD12_Pareto_Frontier"
TIMINGS = {"training_time_s": "n_samples_train", "inference_time_s": "n_samples_test"}


def _cost(row: Record, observations: dict[str, Result], timing: str) -> Record:
    """Require the same timing environment for both endpoints and all sites."""
    metric = row["metric"]
    result = dict(
        design=token(row["design"]),
        metric=metric,
        grade=row["grade"],
        compatibility=row["compatibility"],
        factor=row["factor"],
        before=row["before"],
        after=row["after"],
        datasets=sorted(row["means"]),
        timing=timing,
        status="missing compatible timing or execution context",
    )
    controls = set()
    summary = {}
    sign = -1 if DIRECTIONS.get(metric) == "lower" else 1
    for site, pairs in row["pairs"].items():
        points = []
        for pair in pairs:
            endpoints = []
            for role in ("reference", "candidate"):
                item = observations[pair[role]].row
                if timing in item.get("_incompatible_timings", ()):
                    return dict(result, status="conflicting timing provenance")
                if any(not str(item.get(key) or "").strip() for key in TIMING_CONTEXT):
                    return result
                if not str(item["thread_count"]).isdecimal() or not str(item["thread_count"]).strip("0"):
                    return result
                controls.add(token([item[k] for k in TIMING_CONTEXT] + [item.get("concurrent_workload")]))
                seconds = metric_value(item, timing)
                count = item.get(TIMINGS[timing])
                score = metric_value(item, metric)
                if seconds is None or not seconds or type(count) is not int or count <= 0 or score is None:
                    return result
                endpoints.append((seconds, count, score))
            (a, n, x), (b, m, y) = endpoints
            if not all(isfinite(v) and v > 0 for v in (a / n, b / m, a / b, b / a)):
                return result
            points.append(
                dict(
                    reference_s=a,
                    candidate_s=b,
                    reference_per_sample=a / n,
                    candidate_per_sample=b / m,
                    reference_score=x,
                    candidate_score=y,
                )
            )
        summary[site] = {key: mean(p[key] for p in points) for key in points[0]}
        summary[site]["pairs"] = len(points)
    if len(controls) != 1:
        return dict(result, status="incompatible timing environments")
    control = next(iter(controls))
    values = {k: mean(p[k] for p in summary.values()) for k in summary[site] if k != "pairs"}
    extra = values["candidate_s"] - values["reference_s"]
    gain = sign * (values["candidate_score"] - values["reference_score"])
    cohort = token(
        [
            row["design"][0],
            row["grade"],
            row["compatibility"],
            timing,
            control,
            metric,
            {s: sorted(p["reference"] for p in pairs) for s, pairs in row["pairs"].items()},
        ]
    )
    gain_rate = gain / extra if extra > 0 else None
    return dict(
        result,
        **values,
        status="descriptive",
        environment=control,
        cohort=cohort,
        sites=summary,
        improvement=gain,
        additional_seconds=extra,
        gain_per_additional_second=gain_rate if gain_rate is not None and isfinite(gain_rate) else None,
        relative_overhead=extra / values["reference_s"],
        speedup=values["reference_s"] / values["candidate_s"],
    )


def _frontier(rows: list[Record]) -> list[Record]:
    """Compare only methods with identical reference observations and shared site support."""
    cohorts: dict[str, list[Record]] = defaultdict(list)
    for row in rows:
        if row["status"] == "descriptive":
            cohorts[row["cohort"]].append(row)
    output = []
    for cohort, group in cohorts.items():
        points = []
        for index, row in enumerate(group):
            for role in (("reference", "candidate") if index == 0 else ("candidate",)):
                points.append(
                    dict(
                        cohort=cohort,
                        design=row["design"],
                        metric=row["metric"],
                        grade=row["grade"],
                        compatibility=row["compatibility"],
                        datasets=row["datasets"],
                        timing=row["timing"],
                        method=row["before" if role == "reference" else "after"],
                        role=role,
                        seconds_per_sample=row[role + "_per_sample"],
                        score=row[role + "_score"],
                    )
                )
        sign = -1 if DIRECTIONS.get(group[0]["metric"]) == "lower" else 1
        best = None
        for point in sorted(points, key=lambda p: (p["seconds_per_sample"], -sign * p["score"])):
            score = sign * point["score"]
            cost = point["seconds_per_sample"]
            point["efficient"] = best is None or score > best[0] or (score, cost) == best
            if point["efficient"]:
                best = (score, cost)
            output.append(point)
    return output


def tables(
    shared: list[Record], observations: dict[str, Result], studies: Record, sites: list[str]
) -> dict[str, list[Record]]:
    """Expose missing measurements even when only the frontier is selected."""
    output = {}
    if studies["computational_efficiency"] or studies["pareto_efficiency"]:
        rows = [_cost(row, observations, timing) for row in shared for timing in TIMINGS]
        unavailable = [dict(datasets=sites, status="no compatible timed comparisons")]
        if studies["computational_efficiency"]:
            output[COST] = rows or unavailable
        if studies["pareto_efficiency"]:
            output[FRONT] = _frontier(rows) or unavailable
    return output
