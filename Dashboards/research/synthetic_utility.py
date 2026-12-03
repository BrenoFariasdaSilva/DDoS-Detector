"""Compare explicitly matching bounded synthetic source observations."""

import re

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number


def _key(raw):
    source = raw.get("source")
    if (
        not isinstance(source, dict)
        or not isinstance(source.get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"])
        or type(source.get("size_bytes")) is not int
        or source["size_bytes"] <= 0
    ):
        raise ValueError("Invalid bounded source observation")
    return source["sha256"], source["size_bytes"]


def utility_analyses(quality_documents, evaluation_documents):
    """Join exact observed digests, reject ambiguous quality snapshots and event IDs."""
    quality = {}
    seen = set()
    for path, raw in quality_documents.items():
        if (
            not isinstance(raw, dict)
            or raw.get("schema_version") != 1
            or raw.get("event_kind") != "synthetic_quality_output_snapshot"
        ):
            raise ValueError("Unsupported quality source observation")
        key = _key(raw)
        event = raw.get("event_id")
        if not isinstance(event, str) or not event or event in seen or key in quality:
            raise ValueError("Duplicate or ambiguous quality source observation")
        seen.add(event)
        classes = raw.get("classes")
        if (
            not isinstance(classes, list)
            or not classes
            or not all(
                isinstance(row, dict) and isinstance(row.get("class"), str)
                for row in classes
            )
            or len({row["class"] for row in classes}) != len(classes)
        ):
            raise ValueError("Invalid quality class evidence")
        quality[key] = (path, classes)
    records = []
    for path, raw in evaluation_documents.items():
        if (
            not isinstance(raw, dict)
            or raw.get("schema_version") != 1
            or raw.get("event_kind") != "synthetic_utility_source_observation"
        ):
            raise ValueError("Unsupported evaluation source observation")
        event = raw.get("event_id")
        if not isinstance(event, str) or not event or event in seen:
            raise ValueError("Duplicate evaluation event")
        seen.add(event)
        key = _key(raw)
        if key not in quality:
            continue
        score = metric_number("weighted_f1_score", raw.get("weighted_f1_score"))
        synthetic = metric_number("output_rows", raw.get("synthetic_rows"))
        total = metric_number("n_samples_train", raw.get("n_samples_train"))
        if (
            score is None
            or synthetic is None
            or total is None
            or not 0 < synthetic < total
        ):
            continue
        quality_path, classes = quality[key]
        record = {
            name: raw.get(name)
            for name in (
                "model_name",
                "dataset",
                "feature_set",
                "augmentation_ratio",
                "experiment_run",
                "cache_family",
                "cache_identity",
                "original_split_identity",
            )
        }
        record.update(
            source_sha256=key[0],
            quality_artifact=quality_path,
            evaluation_artifact=path,
            event_id=event,
            weighted_f1_score=score,
            synthetic_rows=synthetic,
            actual_synthetic_to_original_train_ratio=synthetic / (total - synthetic),
        )
        for metric in (
            "mean_shift_standardized",
            "joint_correlation_absolute_difference_mean",
            "low_variance_feature_fraction",
            "reference_near_match_fraction",
        ):
            values = [metric_number(metric, row.get(metric)) for row in classes]
            if all(
                value is not None
                and value >= 0
                and (not metric.endswith("fraction") or value <= 1)
                for value in values
            ):
                record[f"class_mean_{metric}"] = sum(values) / len(values)
        records.append(record)
    if not records:
        return []
    data = pd.DataFrame(records)
    note = "Same observed source SHA-256 and byte size; producer snapshots bracket loading but do not prove the exact consumed bytes. Single source only; fresh evaluations, not cache replays. Quality is an unweighted class mean where complete. No causal or cross-cohort inference."
    output = [
        Analysis(
            "Matched synthetic quality and evaluation source observations",
            data,
            note=note,
        ),
        Analysis(
            "Actual selected synthetic-to-original training ratio",
            data,
            "augmentation_ratio",
            "actual_synthetic_to_original_train_ratio",
            "scatter",
            "model_name",
            note,
        ),
    ]
    for column in data:
        if column.startswith("class_mean_"):
            output.append(
                Analysis(
                    f"Downstream weighted F1 vs {column}",
                    data.dropna(subset=[column]),
                    column,
                    "weighted_f1_score",
                    "scatter",
                    "model_name",
                    note,
                )
            )
    return output
