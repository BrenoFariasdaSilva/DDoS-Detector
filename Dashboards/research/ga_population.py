"""Visualize explicitly persisted GA population and batch telemetry."""

import pandas as pd

from Dashboards.research.contracts import Analysis


def population_analyses(frame, raw=None):
    """Use generation snapshots, never infer cache misses from population size."""
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != 1
        or "population_count" not in raw
        or not isinstance(raw.get("members"), list)
    ):
        return []
    data = pd.DataFrame(raw["members"])
    if (
        not {"f1_score", "selected_count", "pareto_optimal"}.issubset(data.columns)
        or len(data) != raw["population_count"]
    ):
        return []
    counts = raw.get("feature_selection_counts")
    output = [
        Analysis(
            "Surviving population Pareto members",
            data,
            "selected_count",
            "f1_score",
            "scatter",
            "pareto_optimal",
            "One recorded generation; repeated individuals are retained.",
        )
    ]
    if isinstance(counts, list) and counts:
        output.append(
            Analysis(
                "Generation feature selection counts (mask positions)",
                pd.DataFrame(
                    {
                        "feature_index": range(len(counts)),
                        "selected_individuals": counts,
                    }
                ),
                "feature_index",
                "selected_individuals",
            )
        )
    batch = raw.get("evaluation_batch")
    if isinstance(batch, dict):
        summary = dict(batch)
        if batch.get("requested_masks", 0) > 0:
            summary["recovered_request_fraction"] = (
                batch["recovered_mask_requests"] / batch["requested_masks"]
            )
        if batch.get("batch_seconds", 0) > 0:
            summary["new_unique_masks_per_second"] = (
                batch["computed_unique_masks"] / batch["batch_seconds"]
            )
        output.append(
            Analysis(
                "Observed fitness evaluation batch",
                pd.DataFrame([summary]),
                note="Recovered requests include request multiplicity; new unique masks exclude recovered masks.",
            )
        )
    return output
