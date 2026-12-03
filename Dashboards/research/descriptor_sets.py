"""Reconstruct explicit feature sets from consistent native pairwise reports."""

from itertools import combinations

import pandas as pd
from scipy.spatial.distance import jensenshannon

from Dashboards.research.contracts import Analysis
from Dashboards.research.descriptor import CLASS_PATTERN
from Dashboards.research.metric_validation import metric_number


FIELDS = (
    ("N Common Features", "Common Features (A ∩ B)"),
    ("N Extra Features in A", "Extra Features in A (A \\ B)"),
    ("N Extra Features in B", "Extra Features in B (B \\ A)"),
)


def _features(row, count, names):
    n = metric_number("number_of_features", row[count])
    value = row[names]
    if n == 0 and str(value).strip() == "None":
        return set()
    if n is None or not isinstance(value, str):
        raise ValueError("Missing feature list evidence")
    parts = value.split(", ")
    if (
        len(parts) != n
        or len(set(parts)) != n
        or any(not part or "," in part for part in parts)
    ):
        raise ValueError("Ambiguous feature list")
    return set(parts)


def feature_universe_analyses(frame, raw=None):
    if not {
        "Dataset A",
        "Dataset B",
        *(name for pair in FIELDS for name in pair),
    }.issubset(frame.columns):
        return []
    universes = {}
    if len(frame) > 10000:
        raise ValueError("Feature compatibility report exceeds row budget")
    for row in frame.to_dict("records"):
        common, only_a, only_b = (_features(row, *pair) for pair in FIELDS)
        if common & only_a or common & only_b or only_a & only_b:
            raise ValueError("Inconsistent feature intersections")
        for dataset, names in (
            (row["Dataset A"], common | only_a),
            (row["Dataset B"], common | only_b),
        ):
            if (
                not isinstance(dataset, str)
                or not dataset
                or (dataset in universes and universes[dataset] != names)
            ):
                raise ValueError("Conflicting dataset feature universe")
            universes[dataset] = names
    if len(universes) < 2:
        return []
    union = set.union(*universes.values())
    intersection = set.intersection(*universes.values())
    return [
        Analysis(
            "Multi-dataset common feature intersection",
            pd.DataFrame({"feature": sorted(intersection)}),
            note="All datasets represented by consistent explicit pairwise feature lists.",
        ),
        Analysis(
            "Multi-dataset feature coverage",
            pd.DataFrame(
                [
                    {
                        "feature": feature,
                        "datasets_present": sum(
                            feature in names for names in universes.values()
                        ),
                        "dataset_count": len(universes),
                    }
                    for feature in sorted(union)
                ]
            ),
            "feature",
            "datasets_present",
        ),
    ]


def class_drift_analyses(frame, raw=None):
    """Calculate class-composition divergence only for complete, explicit counts."""
    if not {"Dataset Name", "Class Distribution", "Number of Samples"}.issubset(
        frame.columns
    ):
        return []
    distributions = {}
    for row in frame.to_dict("records"):
        name = row["Dataset Name"]
        counts = [
            (label.strip(), int(count))
            for label, count, _ in CLASS_PATTERN.findall(
                str(row["Class Distribution"]).strip("{}")
            )
        ]
        total = metric_number(
            "number_of_samples", str(row["Number of Samples"]).replace(",", "")
        )
        if (
            not isinstance(name, str)
            or not name
            or name in distributions
            or not counts
            or len(dict(counts)) != len(counts)
            or total is None
            or total <= 0
            or sum(count for _, count in counts) != total
        ):
            return []
        distributions[name] = dict(counts)
    if not 2 <= len(distributions) <= 100:
        return []
    labels = sorted(set().union(*(set(values) for values in distributions.values())))
    records = []
    for a, b in combinations(distributions, 2):
        records.append(
            {
                "dataset_a": a,
                "dataset_b": b,
                "pair": f"{a} / {b}",
                "class_js_divergence_bits": float(
                    jensenshannon(
                        [distributions[a].get(label, 0) for label in labels],
                        [distributions[b].get(label, 0) for label in labels],
                        base=2,
                    )
                    ** 2
                ),
            }
        )
    return [
        Analysis(
            "Cross-dataset class composition divergence",
            pd.DataFrame(records),
            "pair",
            "class_js_divergence_bits",
            "scatter",
            note="Jensen–Shannon divergence in bits from complete class counts; label meanings must be comparable. Not feature distribution drift.",
        )
    ]
