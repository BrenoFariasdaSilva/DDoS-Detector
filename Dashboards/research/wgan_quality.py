"""Quality gates and bounded recovery evidence from native WGAN-GP metadata."""

from typing import Any

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import scalar_fields


def quality_analyses(frame, raw=None):
    """Expose class flags, gate thresholds, distribution diagnostics, and recovery attempts."""
    if not isinstance(raw, dict):
        return []
    output = []
    classes = raw.get("classes")
    if isinstance(classes, list):
        flags: list[Any]
        flags, shifts, gates = [], [], []
        marginal: list[dict[str, Any]]
        joint: list[dict[str, Any]]
        marginal, joint = [], []
        for row in classes:
            if not isinstance(row, dict) or "class" not in row:
                continue
            label = row["class"]
            values = row.get("quality_flags", [])
            if isinstance(values, list):
                flags.extend({"class": label, "flag": value} for value in values if isinstance(value, str))
            for feature in row.get("largest_standardized_mean_shifts", []):
                if isinstance(feature, dict):
                    shifts.append({"class": label, **feature})
            diagnostics = row.get("distribution_diagnostics")
            if isinstance(diagnostics, dict) and diagnostics.get("schema_version") == 1:
                features = diagnostics.get("features")
                if isinstance(features, list):
                    marginal.extend(
                        {"class": label, **scalar_fields(feature)}
                        for feature in features
                        if isinstance(feature, dict) and "feature" in feature
                    )
                comparison = diagnostics.get("joint")
                if isinstance(comparison, dict):
                    joint.append({"class": label, **scalar_fields(comparison)})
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
            output.append(Analysis("Synthetic quality rejection flags", pd.DataFrame(flags)))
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
            data = pd.DataFrame(gates).melt(id_vars="class", var_name="measurement", value_name="value")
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
        if marginal:
            output.append(Analysis("Class and feature distribution diagnostics", pd.DataFrame(marginal)))
        if joint:
            output.append(Analysis("Class diversity and joint distribution diagnostics", pd.DataFrame(joint)))
    collisions = raw.get("exact_label_collisions")
    if isinstance(collisions, dict) and isinstance(collisions.get("classes"), dict):
        collision_rows = [
            {"class": label, **scalar_fields(metrics)}
            for label, metrics in collisions["classes"].items()
            if isinstance(metrics, dict)
        ]
        if collision_rows:
            output.append(Analysis("Exact cross-class feature collisions", pd.DataFrame(collision_rows)))
    recovery = raw.get("generation_quality_recovery", raw.get("recovery"))
    if isinstance(recovery, dict):
        for family in ("attempts", "repairs"):
            records = recovery.get(family)
            if isinstance(records, list):
                data = pd.DataFrame([scalar_fields(row) for row in records if isinstance(row, dict)])
                output.append(Analysis(f"Generation recovery — {family}", data))
        output.append(Analysis("Generation recovery summary", pd.DataFrame([scalar_fields(recovery)])))
    return output
