"""Compare selected observational sidecars without inferring unrecorded history."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.hpo_states import trial_state_analyses
from Dashboards.research.lifecycle import lifecycle_analyses
from Dashboards.research.ga_evolution import generation_evolution


def telemetry_collection(documents, kind):
    """Require distinct event IDs and retain source labels for all records."""
    records = []
    ids = set()
    for source, raw in documents.items():
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            raise ValueError("Unsupported telemetry schema")
        event = raw.get("event_id")
        if not isinstance(event, str) or not event or event in ids:
            raise ValueError("Missing or duplicate event identity")
        ids.add(event)
        if kind == "ga":
            if not {"generation", "state_id", "population_count", "members"}.issubset(
                raw
            ):
                raise ValueError("Not a GA population event")
            batch = raw.get("evaluation_batch") or {}
            records.append(
                {
                    "source_artifact": source,
                    "event_id": event,
                    "generation": raw["generation"],
                    "state_id": raw["state_id"],
                    "population_count": raw["population_count"],
                    **batch,
                }
            )
        else:
            records.append({**raw, "source_artifact": source})
    frame = pd.DataFrame(records)
    if kind == "hpo":
        return trial_state_analyses(frame)
    if kind == "stacking":
        return lifecycle_analyses(frame)
    if kind != "ga" or frame.empty:
        return []
    output = [
        Analysis(
            "Selected GA population events",
            frame,
            note="Multiple events for one generation remain separate; do not assume independent runs.",
        )
    ]
    for metric in (
        "population_count",
        "computed_unique_masks",
        "recovered_mask_requests",
        "requested_masks",
        "completed_mask_requests",
        "batch_seconds",
    ):
        if metric in frame:
            output.append(
                Analysis(
                    f"GA recorded generation — {metric}",
                    frame.dropna(subset=[metric]),
                    "generation",
                    metric,
                    "scatter",
                    "state_id",
                )
            )
    return output + generation_evolution(documents)
