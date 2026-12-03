"""Display observed cache persistence events without claiming current process state."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.coordinator_lifecycle import coordinator_analyses


def lifecycle_analyses(frame, raw=None):
    """Keep every observed attempt, not only the latest state of a configuration."""
    coordinator = coordinator_analyses(frame, raw)
    if (
        isinstance(raw, dict)
        and raw.get("schema_version") == 1
        and raw.get("event_kind") == "stacking_cache_persistence"
    ):
        frame = pd.DataFrame([raw])
    if not {
        "event_id",
        "state",
        "cache_family",
        "cache_identity",
        "experiment_run",
        "recorded_utc",
    }.issubset(frame.columns):
        return coordinator
    data = frame[frame.state.isin(["persistence_verified", "persistence_failed"])].copy()
    if data.empty:
        return coordinator
    if data.event_id.duplicated().any():
        raise ValueError("Ambiguous lifecycle event identity")
    data["recorded_utc"] = pd.to_datetime(data.recorded_utc, utc=True, errors="coerce")
    data = data.dropna(subset=["recorded_utc"]).sort_values("recorded_utc")
    return coordinator + [
        Analysis(
            "Observed cache persistence events",
            data,
            "recorded_utc",
            "state",
            "scatter",
            note=(
                "Verified means the producer recovered the row from synchronized caches at event time, not that the row"
                " remains valid today. Failure concerns cache persistence only."
            ),
        ),
        Analysis(
            "Cache persistence event counts",
            data.groupby("state").size().rename("events").reset_index(),
            "state",
            "events",
        ),
    ]
