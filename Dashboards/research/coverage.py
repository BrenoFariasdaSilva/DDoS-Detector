"""Explicit experimental plans and evidence-based coverage reporting."""

import json

import pandas as pd

from Dashboards.research.identity import canonical_observations
from utils.stacking.statistics_analysis import metric_value

KEYS = ("cache_family", "cache_identity", "experiment_run")


def coverage(plan, observations):
    """Compare a declared plan against validated observations; never infer failure."""
    if not isinstance(plan, list) or not plan or len(plan) > 50000:
        raise ValueError("Plan must contain 1–50,000 explicit experiment records")
    records = canonical_observations(observations)
    if not records and not observations.empty:
        raise ValueError("Observation identities are missing, duplicate or invalid")
    families = {row["cache_family"] for row in records}
    complete = {
        tuple(row[key] for key in KEYS) for row in records if metric_value(row, "weighted_f1_score") is not None
    }
    seen = set()
    result = []
    for row in plan:
        if not isinstance(row, dict) or not set(KEYS).issubset(row):
            raise ValueError("Each expected experiment needs family, identity and run")
        identity = row["cache_identity"]
        if isinstance(identity, str):
            identity = json.loads(identity)
        run = row["experiment_run"]
        if (
            not isinstance(identity, list)
            or len(identity) != 8
            or not all(isinstance(value, str) for value in identity)
            or not isinstance(run, int)
            or isinstance(run, bool)
            or run < 1
            or not isinstance(row["cache_family"], str)
            or not row["cache_family"]
        ):
            raise ValueError("Invalid planned experiment identity")
        if families and row["cache_family"] not in families:
            raise ValueError("Plan cache family is outside the selected observation scope")
        pending = row.get("resource_pending", False)
        if type(pending) is not bool or (pending and row.get("skip") is not False):
            raise ValueError("Invalid resource status for planned experiment")
        key = (row["cache_family"], json.dumps(identity), run)
        if key in seen:
            raise ValueError("Duplicate planned experiment identity")
        seen.add(key)
        # A historical variant can share the eight-field key even when the producer rejected it for this plan.
        status = "completed" if key in complete and not pending else "skipped" if row.get("skip") is True else "pending"
        result.append(dict(zip(KEYS, key), status=status))
    return pd.DataFrame(result)
