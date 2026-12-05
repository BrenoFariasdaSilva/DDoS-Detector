"""Matched parameter contrasts and explicit multidimensional trial views."""

from typing import Any

from collections import defaultdict
from itertools import combinations
import json

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import payload
from Dashboards.research.metric_validation import metric_number

MAX_PAIRS = 10_000
MAX_PARAMETERS = 12


def parameter_rows(frame):
    """Only scalar, JSON-serializable parameter values and valid observed objectives."""
    rows = []
    for record in frame.to_dict("records"):
        params = payload(record.get("params"))
        score = metric_number("f1_score", record.get("f1_score"))
        if not isinstance(params, dict) or score is None or not params:
            continue
        if len(params) > MAX_PARAMETERS or any(
            not isinstance(name, str) or type(value) not in (str, int, float, bool, type(None))
            for name, value in params.items()
        ):
            continue
        try:
            encoded = {name: json.dumps(value, allow_nan=False) for name, value in params.items()}
        except (ValueError, TypeError):
            continue
        rows.append((encoded, score))
    return rows


def matched_parameter_contrasts(rows):
    """Compare one parameter while holding every other recorded parameter fixed.

    Exclude repeated cells, mixed parameter sets, and over-budget pair families.
    These are descriptive matched differences, not a causal importance estimator.
    """
    strata: defaultdict[Any, Any] = defaultdict(lambda: defaultdict(list))
    for params, score in rows:
        for name, value in params.items():
            rest = tuple(sorted((key, item) for key, item in params.items() if key != name))
            strata[(name, rest)][value].append(score)
    count = sum(len(levels) * (len(levels) - 1) // 2 for levels in strata.values())
    if count > MAX_PAIRS:
        return pd.DataFrame()
    differences = defaultdict(list)
    for (name, _), levels in strata.items():
        unique = {key: scores[0] for key, scores in levels.items() if len(scores) == 1}
        for left, right in combinations(sorted(unique), 2):
            differences[(name, left, right)].append(unique[right] - unique[left])
    return pd.DataFrame(
        [
            {
                "parameter": name,
                "baseline_value": left,
                "candidate_value": right,
                "matched_backgrounds": len(values),
                "mean_delta_f1": sum(values) / len(values),
                "min_delta_f1": min(values),
                "max_delta_f1": max(values),
            }
            for (name, left, right), values in differences.items()
        ]
    )


def interaction_analyses(frame, label):
    rows = parameter_rows(frame)
    if not rows:
        return []
    result = []
    contrasts = matched_parameter_contrasts(rows)
    if not contrasts.empty:
        result.append(
            Analysis(
                f"Matched parameter contrasts — {label}",
                contrasts,
                "parameter",
                "mean_delta_f1",
                "scatter",
                note=(
                    "Exact other-parameter backgrounds; ambiguous duplicate cells excluded. Legacy objectives may"
                    " contain failure fallbacks. Not fANOVA or causal importance."
                ),
            )
        )
    # Avoid mixing conditional search spaces in one parallel-coordinate chart.
    groups = defaultdict(list)
    for params, score in rows:
        groups[tuple(sorted(params))].append({**{f"param: {k}": v for k, v in params.items()}, "f1_score": score})
    for index, (keys, records) in enumerate(groups.items(), 1):
        if len(records) < 2:
            continue
        result.append(
            Analysis(
                f"Parallel parameter coordinates — {label} [{index}]",
                pd.DataFrame(records),
                "f1_score",
                "f1_score",
                "parallel",
                note=(
                    "Categorical parameter values are encoded as labelled discrete levels; no interpolation or inferred"
                    " search-space coverage."
                ),
            )
        )
    return result
