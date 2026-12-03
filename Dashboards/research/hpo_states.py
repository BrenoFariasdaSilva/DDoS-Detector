"""Inspect explicit HPO evaluation event metadata, not inferred Optuna state."""

import pandas as pd

from Dashboards.research.contracts import Analysis


def trial_state_analyses(frame, raw=None):
    """Separate observed evaluation failure from valid zero performance."""
    if isinstance(raw, dict) and raw.get("schema_version") == 1 and "evaluation_state" in raw and "trial_hash" in raw:
        frame = pd.DataFrame([raw])
    if not {"evaluation_state", "trial_hash"}.issubset(frame.columns):
        return []
    result = [Analysis("Recorded HPO evaluation outcomes", frame)]
    counts = frame.groupby("evaluation_state", dropna=False).size().rename("events").reset_index()
    result.append(Analysis("HPO evaluation outcome counts", counts, "evaluation_state", "events", note="Recorded evaluation attempts, not unique planned trials; legacy cache rows do not establish success or failure."))
    if {"expected_folds", "valid_folds"}.issubset(frame.columns):
        output = frame.dropna(subset=["expected_folds", "valid_folds"])
        result.append(Analysis("Observed fold coverage", output, "expected_folds", "valid_folds", "scatter", "evaluation_state"))
    return result
