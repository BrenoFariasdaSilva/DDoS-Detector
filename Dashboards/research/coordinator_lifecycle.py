"""Read explicit grid-scoped coordinator history, not inferred liveness."""

import json
import pandas as pd

from Dashboards.research.contracts import Analysis

STATES = {
    "dequeued",
    "training_started",
    "cache_recovered",
    "computed",
    "skipped",
    "failed",
    "child_exit",
    "termination_requested",
}


def coordinator_analyses(frame, raw=None):
    if (
        isinstance(raw, dict)
        and raw.get("event_kind") == "stacking_coordinator_transition"
    ):
        frame = pd.DataFrame([raw])
    required = {
        "event_kind",
        "event_id",
        "grid_id",
        "execution_id",
        "sequence",
        "cache_identity",
        "cache_family",
        "experiment_run",
        "global_id",
        "state",
        "recorded_utc",
    }
    if not required.issubset(frame.columns):
        return []
    data = frame.loc[frame.event_kind.eq("stacking_coordinator_transition")].copy()
    if data.empty:
        return []
    if (
        data.event_id.duplicated().any()
        or not data.state.isin(STATES).all()
        or not all(
            data[column]
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
            for column in ("event_id", "grid_id", "execution_id", "cache_family")
        )
    ):
        raise ValueError("Invalid or duplicate coordinator event")

    def identity(value):
        if (
            isinstance(value, list)
            and len(value) == 8
            and all(isinstance(part, str) for part in value)
        ):
            return json.dumps(value)
        raise ValueError("Invalid coordinator identity")

    data["cache_identity"] = data.cache_identity.map(identity)
    for column in ("sequence", "global_id", "experiment_run"):
        from Dashboards.research.metric_validation import valid_metric

        values, valid = valid_metric(data[column], counts=True)
        if not valid.all() or not (values > 0).all():
            raise ValueError(f"Invalid coordinator {column}")
        data[column] = values.astype(int)
    if data.duplicated(["grid_id", "sequence"]).any():
        raise ValueError("Duplicate grid sequence")
    data["recorded_utc"] = pd.to_datetime(data.recorded_utc, utc=True, errors="coerce")
    if data.recorded_utc.isna().any():
        raise ValueError("Invalid coordinator event timestamp")
    keys = ["grid_id", "global_id", "cache_family", "cache_identity", "experiment_run"]
    if data[keys].drop_duplicates().duplicated(["grid_id", "global_id"]).any():
        raise ValueError("Contradictory task identity within grid")
    latest = data.sort_values("sequence").drop_duplicates(keys, keep="last")
    note = "Last selected recorded event per task and grid, not current liveness. Missing/older events do not prove failure, and a termination request does not prove termination."
    return [
        Analysis(
            "Coordinator task transition history",
            data.sort_values("recorded_utc"),
            "recorded_utc",
            "state",
            "scatter",
            "grid_id",
            note,
        ),
        Analysis("Last observed coordinator transition per task", latest, note=note),
        Analysis(
            "Last observed task-state counts by grid",
            latest.groupby(["grid_id", "state"]).size().rename("tasks").reset_index(),
            "state",
            "tasks",
            color="grid_id",
            note=note,
        ),
    ]
