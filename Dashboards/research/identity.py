"""Validate canonical identities exported by the existing statistics producer."""

import json

from utils.stacking.statistics_analysis import context, text
from Dashboards.analytics import finite_number
from utils.stacking.statistics_identity import observation_variant


def consistent_identity(row, identity):
    """Reject contradictions while allowing unavailable historical metadata."""
    for index, name in (
        (0, "execution_mode"),
        (1, "data_source"),
        (2, "experiment_mode"),
        (5, "hyperparameter_mode"),
        (6, "feature_set"),
        (7, "model_name"),
    ):
        value = text(row.get(name))
        if name == "hyperparameter_mode":
            value = {
                "Default Hyperparameters": "default",
                "Optimized Hyperparameters": "optimized",
            }.get(value, value)
        if value and value != identity[index]:
            return False
    ratio = text(row.get("augmentation_ratio"))
    if ratio:
        actual, expected = finite_number(ratio), finite_number(identity[3])
        if actual is None or expected is None or actual != expected:
            return False
    attacks = text(row.get("attack_types_combined"))
    if attacks:
        try:
            actual = json.loads(attacks)
            if actual == [] and identity[4] in {"None", "", "null"}:
                return True
            expected = json.loads(identity[4])
            if (
                not isinstance(actual, list)
                or not isinstance(expected, list)
                or sorted(map(str, actual)) != sorted(map(str, expected))
            ):
                return False
        except (ValueError, TypeError):
            return False
    return True


def canonical_observations(frame):
    """Accept only producer-exported identities; reject ambiguous duplicate rows."""
    required = {
        "cache_family",
        "cache_identity",
        "experiment_run",
        "dataset",
        "execution_mode",
        "cv_method",
        "n_samples_test",
    }
    if not required.issubset(frame.columns):
        return []
    rows = []
    seen: dict[tuple, dict] = {}
    for row in frame.to_dict("records"):
        try:
            identity = json.loads(row["cache_identity"])
            run = int(str(row["experiment_run"]))
            if (
                not isinstance(identity, list)
                or len(identity) != 8
                or not all(isinstance(x, str) for x in identity)
                or run < 1
                or not consistent_identity(row, identity)
            ):
                return []
            row["experiment_run"] = run
            row["cache_identity"] = json.dumps(identity)
            key = (row["cache_family"], row["cache_identity"], run, observation_variant(row))
            if context(row) is None:
                return []
            if key in seen:
                from utils.stacking.cache_identity import measurement_token

                if measurement_token(seen[key]) != measurement_token(row):
                    return []
                continue
            seen[key] = row
            rows.append(row)
        except (ValueError, TypeError, KeyError, OverflowError):
            return []
    return rows
