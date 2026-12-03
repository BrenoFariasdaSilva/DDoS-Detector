"""Compare actual surviving members and feature positions across GA events."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number


def generation_evolution(documents):
    members, counts = [], []
    widths = {}
    cells = 0
    for source, raw in documents.items():
        entries = raw.get("members")
        if (
            not isinstance(entries, list)
            or not entries
            or len(entries) != raw.get("population_count")
        ):
            continue
        state = raw.get("state_id")
        event = raw.get("event_id")
        generation = metric_number("generation", raw.get("generation"))
        if (
            not isinstance(state, str)
            or not isinstance(event, str)
            or generation is None
        ):
            raise ValueError("Invalid GA generation identity")
        masks = []
        staged = []
        for row in entries:
            mask = row.get("mask") if isinstance(row, dict) else None
            score = (
                metric_number("f1_score", row.get("f1_score"))
                if isinstance(row, dict)
                else None
            )
            if (
                not isinstance(mask, str)
                or not mask
                or set(mask) - {"0", "1"}
                or score is None
                or row.get("selected_count") != mask.count("1")
                or type(row.get("pareto_optimal")) is not bool
            ):
                raise ValueError("Invalid population member")
            if state in widths and widths[state] != len(mask):
                raise ValueError("Inconsistent mask width within state")
            widths[state] = len(mask)
            cells += len(mask)
            if cells > 2_000_000:
                raise ValueError("Selected GA evolution exceeds mask-cell budget")
            masks.append(mask)
            if row["pareto_optimal"]:
                staged.append(
                    {
                        "state_id": state,
                        "event_id": event,
                        "source_artifact": source,
                        "generation": generation,
                        "mask": mask,
                        "selected_count": mask.count("1"),
                        "f1_score": score,
                    }
                )
        members.extend(staged)
        counts.extend(
            {
                "state_id": state,
                "event_id": event,
                "generation": generation,
                "feature_index": index,
                "selected_fraction": sum(mask[index] == "1" for mask in masks)
                / len(masks),
            }
            for index in range(widths[state])
        )
    note = "Surviving populations only. Repeated generation events remain separate; mask positions are comparable only within the same feature ordering and state."
    output = []
    if members:
        output.append(
            Analysis(
                "Recorded Pareto member evolution",
                pd.DataFrame(members),
                "generation",
                "f1_score",
                "scatter",
                "state_id",
                note,
            )
        )
    if counts:
        output.append(
            Analysis(
                "Recorded generation selection frequencies by mask position",
                pd.DataFrame(counts),
                "generation",
                "selected_fraction",
                "scatter",
                "feature_index",
                note,
            )
        )
    return output
