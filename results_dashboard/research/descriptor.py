"""Dataset composition and preprocessing analytics from descriptor reports."""

import re

import pandas as pd

from results_dashboard.research.contracts import Analysis

CLASS_PATTERN = re.compile(r"(?:^|,\s*)([^:,{}]+):\s*([0-9]+)\s*\(([0-9.]+)%\)")
MISSING_PATTERN = re.compile(r"(?:^|,\s*)([^,]+?)\s*\(([0-9]+)\)")


def descriptor_analyses(frame, raw=None):
    """Keep each source dataset distinct and preserve producer-reported percentages."""
    result = []
    classes = []
    missing = []
    types = []
    for _, row in frame.iterrows():
        dataset = row.get("Dataset Name", "Unnamed observation")
        for label, count, percent in CLASS_PATTERN.findall(
            str(row.get("Class Distribution", "")).strip("{}")
        ):
            classes.append(
                {
                    "dataset": dataset,
                    "class": label.strip(),
                    "count": int(count),
                    "percent": float(percent),
                }
            )
        for feature, count in MISSING_PATTERN.findall(
            str(row.get("Missing Values", ""))
        ):
            missing.append(
                {"dataset": dataset, "feature": feature.strip(), "count": int(count)}
            )
        for count, kind in re.findall(
            r"(\d+) (numeric|integer|categorical|other)",
            str(row.get("Feature Types", "")),
        ):
            types.append({"dataset": dataset, "type": kind, "count": int(count)})
    if classes:
        table = pd.DataFrame(classes)
        result.extend(
            [
                Analysis(
                    "Class distribution", table, "class", "count", color="dataset"
                ),
                Analysis("Class imbalance", table, "class", "percent", color="dataset"),
            ]
        )
    if missing:
        result.append(
            Analysis(
                "Missing values by feature",
                pd.DataFrame(missing),
                "feature",
                "count",
                color="dataset",
            )
        )
    if types:
        result.append(
            Analysis(
                "Feature types", pd.DataFrame(types), "type", "count", color="dataset"
            )
        )
    fields = [
        name
        for name in frame
        if name.startswith(
            ("removed_rows_", "rows_after_", "dropped_", "features_transformed_")
        )
        or name == "original_num_rows"
    ]
    if fields:
        numeric = frame[fields].apply(pd.to_numeric, errors="coerce")
        for index, row in numeric.iterrows():
            label = str(frame.loc[index].get("Dataset Name", index))
            table = row.dropna().rename_axis("stage").reset_index(name="value")
            counts = table[~table.stage.str.endswith("_proportion")]
            proportions = table[table.stage.str.endswith("_proportion")]
            result.append(
                Analysis(
                    f"Preprocessing counts — {label} [{index}]",
                    counts,
                    "stage",
                    "value",
                )
            )
            result.append(
                Analysis(
                    f"Preprocessing proportions — {label} [{index}]",
                    proportions,
                    "stage",
                    "value",
                )
            )
    columns = [
        name
        for name in (
            "Dataset Name",
            "Number of Samples",
            "Number of Features",
            "Number of Labels",
        )
        if name in frame
    ]
    if len(columns) > 1:
        result.append(Analysis("Dataset composition comparison", frame[columns]))
    return result
