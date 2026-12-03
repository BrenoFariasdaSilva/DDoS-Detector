"""Quality gates and bounded recovery evidence from native WGAN-GP metadata."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import scalar_fields


def quality_analyses(frame, raw=None):
    """Expose only explicit class flags, gate thresholds and recovery attempts."""
    if not isinstance(raw, dict):
        return []
    output = []
    classes = raw.get("classes")
    if isinstance(classes, list):
        flags, shifts, gates = [], [], []
        for row in classes:
            if not isinstance(row, dict) or "class" not in row:
                continue
            label = row["class"]
            values = row.get("quality_flags", [])
            if isinstance(values, list):
                flags.extend(
                    {"class": label, "flag": value}
                    for value in values
                    if isinstance(value, str)
                )
            for feature in row.get("largest_standardized_mean_shifts", []):
                if isinstance(feature, dict):
                    shifts.append({"class": label, **feature})
            if {
                "joint_correlation_absolute_difference_mean",
                "effective_correlation_difference_limit",
            }.issubset(row):
                gates.append(
                    {
                        "class": label,
                        "difference": row["joint_correlation_absolute_difference_mean"],
                        "limit": row["effective_correlation_difference_limit"],
                    }
                )
        if flags:
            output.append(
                Analysis("Synthetic quality rejection flags", pd.DataFrame(flags))
            )
        if shifts:
            data = pd.DataFrame(shifts)
            output.append(
                Analysis(
                    "Largest standardized feature mean shifts",
                    data,
                    "feature",
                    "standardized_absolute_mean_shift",
                    "bar",
                    "class",
                )
            )
        if gates:
            data = pd.DataFrame(gates).melt(
                id_vars="class", var_name="measurement", value_name="value"
            )
            output.append(
                Analysis(
                    "Correlation difference versus acceptance limit",
                    data,
                    "class",
                    "value",
                    "bar",
                    "measurement",
                )
            )
    recovery = raw.get("generation_quality_recovery", raw.get("recovery"))
    if isinstance(recovery, dict):
        for family in ("attempts", "repairs"):
            records = recovery.get(family)
            if isinstance(records, list):
                data = pd.DataFrame(
                    [scalar_fields(row) for row in records if isinstance(row, dict)]
                )
                output.append(Analysis(f"Generation recovery — {family}", data))
        output.append(
            Analysis(
                "Generation recovery summary", pd.DataFrame([scalar_fields(recovery)])
            )
        )
    return output
