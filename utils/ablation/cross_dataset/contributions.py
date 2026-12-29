"""Describe compatible component changes with one vote per dataset."""

from collections import defaultdict
from math import ulp
from statistics import mean, median, stdev

import numpy as np

from utils.stacking.statistics_analysis import DIRECTIONS
from utils.stacking.statistics_identity import persisted_value, token

from ..effects import Record, class_scores
from ..observations import Result
from .options import STUDIES

TABLES = (
    "CD01_Component_Contributions",
    "CD02_Direction_Consistency",
    "CD03_Magnitude_Consistency",
    "CD04",
    "CD05_Feature_Selection",
    "CD06_Augmentation_Effectiveness",
    "CD07_Augmentation_Dose_Response",
    "CD08_Hyperparameter_Optimization",
    "CD09_Ensemble_Contributions",
    "CD10_Per_Class",
)
FACTORS = {"feature": 4, "augmentation": 5, "hp": 7, "classifier": 8}


def _spread(values: list[float]) -> Record:
    """Report between-site dispersion or within-site repeat variation."""
    low, high = np.quantile(values, (0.25, 0.75))
    return dict(
        mean=mean(values),
        median=median(values),
        sd=stdev(values) if len(values) > 1 else None,
        iqr=float(high - low),
        minimum=min(values),
        maximum=max(values),
    )


def contribution(row: Record, units: Record, band: Record) -> Record:
    """Keep signed differences separate from direction and practical magnitude."""
    metric = row["metric"]
    sign = -1 if DIRECTIONS.get(metric) == "lower" else 1
    margin = band["thresholds"].get(metric, 0) if band["enabled"] else 0
    values = list(row["means"].values())
    oriented = [sign * v for v in values]
    # Subtraction of unit-scale scores can round across a declared decimal boundary.
    boundary = margin + ulp(1.0) if margin else 0
    wins = sum(v > boundary for v in oriented)
    losses = sum(v < -boundary for v in oriented)
    return dict(
        design=token(row["design"]),
        datasets=sorted(row["means"]),
        dataset_count=len(values),
        declared_sources=len({units[s] for s in row["means"] if s in units}),
        undeclared_datasets=sorted(set(row["means"]) - units.keys()),
        **{k: row[k] for k in ("metric", "factor", "before", "after", "compatibility", "grade")},
        direction="higher" if sign == 1 else "lower",
        signed=_spread(values),
        improvement=_spread(oriented),
        threshold=margin,
        improved=wins,
        worsened=losses,
        neutral=len(values) - wins - losses,
        consistency_percent=100 * wins / len(values),
        interpretation="descriptive",
        site_effects={
            s: dict(
                pairs=len(pairs),
                signed=_spread([p["delta"] for p in pairs]),
                improvement=sign * row["means"][s],
                source_unit=units.get(s),
            )
            for s, pairs in row["pairs"].items()
        },
    )


def _classes(row: Record, observations: dict[str, Result], units: Record, band: Record) -> list[Record]:
    """Use only verified exact class vocabularies and observed paired class scores."""
    if row["compatibility"] != "exact" or row["grade"] != "A":
        return []
    grouped: dict[str, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    for site, pairs in row["pairs"].items():
        for pair in pairs:
            left, right = (observations[pair[key]].row for key in ("reference", "candidate"))
            labels = persisted_value(left, "classes")
            if not isinstance(labels, list) or labels != persisted_value(right, "classes"):
                continue
            a, b = class_scores(left), class_scores(right)
            for label in sorted(a.keys() & b.keys() & set(map(str, labels))):
                grouped[label][site].append(dict(pair, delta=b[label] - a[label]))
    output = []
    for label, sites in grouped.items():
        if len(sites) < 2:
            continue
        means = {s: mean(p["delta"] for p in pairs) for s, pairs in sites.items()}
        item = dict(
            row, metric="f1_score", pairs=dict(sites), means=means, design=[row["design"][:-1], "f1_score", label]
        )
        output.append(dict(contribution(item, units, band), label=label, pairs=dict(sites)))
    return output


def tables(
    shared: list[Record], observations: dict[str, Result], config: Record, units: Record
) -> dict[str, list[Record]]:
    """Route each supported estimand to the requested studies only."""
    enabled = config["studies"]
    band = config["practical_equivalence"]
    output: dict[str, list[Record]] = {t: [] for i, t in enumerate(TABLES) if i != 3 and enabled[STUDIES[i]]}
    classes: dict[tuple, Record] = {}
    for row in shared:
        item = contribution(row, units, band)
        sample = next(iter(row["pairs"].values()))[0]
        left, right = (observations[sample[k]].row for k in ("reference", "candidate"))
        item.update(reference_model=left.get("model_name"), candidate_model=right.get("model_name"))
        for index in (0, 1, 2, FACTORS[row["factor"]]):
            if TABLES[index] in output:
                fields: tuple[str, ...]
                if index == 1:
                    fields = ("signed", "improvement", "site_effects")
                elif index == 2:
                    fields = ("improved", "worsened", "neutral", "threshold", "consistency_percent", "site_effects")
                else:
                    fields = ()
                output[TABLES[index]].append({k: v for k, v in item.items() if k not in fields})
        if row["factor"] == "augmentation" and TABLES[6] in output:
            start, end = float(row["before"]), float(row["after"])
            output[TABLES[6]].append(
                dict(
                    item,
                    dose_series=token(
                        [
                            row["design"][0],
                            row["metric"],
                            row["grade"],
                            row["compatibility"],
                            right.get("augmentation_method"),
                            right.get("augmentation_allocation"),
                            {s: sorted(p["reference"] for p in pairs) for s, pairs in row["pairs"].items()},
                        ]
                    ),
                    reference_ratio=start,
                    ratio=end,
                    improvement_per_ratio=item["improvement"]["mean"] / (end - start),
                )
            )
        if TABLES[9] in output:
            key = tuple(row["design"][:-1])
            entry = classes.setdefault(key, dict(row, pairs=defaultdict(dict)))
            for site, pairs in row["pairs"].items():
                for pair in pairs:
                    entry["pairs"][site][pair["reference"], pair["candidate"]] = pair
    _slopes(output.get(TABLES[6], []))
    for entry in classes.values():
        entry["pairs"] = {s: list(p.values()) for s, p in entry["pairs"].items()}
        output[TABLES[9]].extend(_classes(entry, observations, units, band))
    return output


def _slopes(rows: list[Record]) -> None:
    """Compute adjacent changes only for unambiguous doses with identical reference observations."""
    series: dict[str, list[Record]] = defaultdict(list)
    for row in rows:
        series[row["dose_series"]].append(row)
    for group in series.values():
        ordered = sorted(group, key=lambda r: r["ratio"])
        distinct = len(set(r["ratio"] for r in ordered)) == len(group)
        for i, row in enumerate(ordered):
            row.update(previous_ratio=None, incremental_improvement=None, incremental_slope=None)
            if i and distinct:
                previous = ordered[i - 1]
                delta = row["improvement"]["mean"] - previous["improvement"]["mean"]
                row.update(
                    previous_ratio=previous["ratio"],
                    incremental_improvement=delta,
                    incremental_slope=delta / (row["ratio"] - previous["ratio"]),
                )
