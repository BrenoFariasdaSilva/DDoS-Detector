"""Validate canonical identities exported by the existing statistics producer."""

import json

from utils.stacking.statistics_analysis import context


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
    seen = set()
    for row in frame.to_dict("records"):
        try:
            identity = json.loads(row["cache_identity"])
            run = int(str(row["experiment_run"]))
            if (
                not isinstance(identity, list)
                or len(identity) != 8
                or not all(isinstance(x, str) for x in identity)
                or run < 1
            ):
                return []
            row["experiment_run"] = run
            row["cache_identity"] = json.dumps(identity)
            key = (row["cache_family"], row["cache_identity"], run)
            if key in seen or context(row) is None:
                return []
            seen.add(key)
            rows.append(row)
        except (ValueError, TypeError, KeyError, OverflowError):
            return []
    return rows
