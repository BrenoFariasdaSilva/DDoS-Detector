"""Per-class reports and labelled confusion matrix transformations."""

import pandas as pd
import numpy as np

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import payload
from Dashboards.research.metric_validation import valid_metric

RESERVED = {"accuracy", "macro avg", "weighted avg", "micro avg", "samples avg"}


def classification_analyses(frame, raw=None):
    """Only accept actual classification report and matrix schemas."""
    result = []
    cached = []
    if "per_class_f1_scores" in frame:
        for index, row in frame.iterrows():
            values = payload(row.get("per_class_f1_scores"))
            if isinstance(values, list):
                for item in values:
                    if isinstance(item, dict) and {"class_label", "f1_score"}.issubset(
                        item
                    ):
                        cached.append(
                            {
                                **{
                                    key: row.get(key)
                                    for key in (
                                        "cache_identity",
                                        "experiment_run",
                                        "model_name",
                                        "feature_set",
                                        "augmentation_ratio",
                                    )
                                },
                                "observation": str(index),
                                "label": item["class_label"],
                                "f1-score": item["f1_score"],
                            }
                        )
    elif isinstance(raw, list):
        cached = [
            {"label": item["class_label"], "f1-score": item["f1_score"]}
            for item in raw
            if isinstance(item, dict) and {"class_label", "f1_score"}.issubset(item)
        ]
    if cached:
        data = pd.DataFrame(cached)
        data["f1-score"], valid = valid_metric(data["f1-score"])
        valid &= data.label.map(
            lambda value: isinstance(value, str) and bool(value.strip())
        )
        identity = ["observation", "label"] if "observation" in data else ["label"]
        valid &= ~data.duplicated(identity, keep=False)
        clean = data[valid].copy()
        result.append(
            Analysis(
                "Cached per-class F1",
                clean,
                "label",
                "f1-score",
                "scatter",
                note=f"Only F1 is persisted; {int((~valid).sum())} invalid observations excluded.",
            )
        )
        for dimension in (
            "model_name",
            "feature_set",
            "augmentation_ratio",
            "experiment_run",
        ):
            if dimension in clean and clean[dimension].notna().any():
                result.append(
                    Analysis(
                        f"Per-class F1 by {dimension}",
                        clean,
                        "label",
                        "f1-score",
                        "scatter",
                        dimension,
                        "Individual observations; different evaluation cohorts are not pooled.",
                    )
                )
    if isinstance(raw, dict):
        raw = raw.get("per_class", raw)
        rows = (
            [
                {"label": name, **metrics}
                for name, metrics in raw.items()
                if name not in RESERVED
                and isinstance(metrics, dict)
                and {"precision", "recall", "f1-score", "support"}.issubset(metrics)
            ]
            if isinstance(raw, dict)
            else []
        )
        if rows:
            frame = pd.DataFrame(rows)
    if {"label", "precision", "recall", "f1-score", "support"}.issubset(frame.columns):
        data = frame[~frame.label.isin(RESERVED)].copy()
        data = data[
            data.label.map(lambda value: isinstance(value, str) and bool(value.strip()))
            & ~data.label.duplicated(keep=False)
        ]
        for metric in ("precision", "recall", "f1-score", "support"):
            values, valid = valid_metric(data[metric], counts=metric == "support")
            clean = data.loc[valid, ["label"]].assign(**{metric: values[valid]})
            result.append(
                Analysis(
                    f"Per-class {metric}",
                    clean,
                    "label",
                    metric,
                    note=f"{int((~valid).sum())} invalid observations excluded.",
                )
            )
    if "true_label" in frame:
        labels = frame.true_label.astype(str).tolist()
        columns = [column for column in frame if column != "true_label"]
        if len(set(labels)) == len(labels) and set(labels) == set(columns):
            typed = frame[labels]
            if any(
                isinstance(value, (bool, np.bool_)) for value in typed.to_numpy().flat
            ):
                return result
            values = typed.apply(pd.to_numeric, errors="coerce")
            # Raw matrices have integral counts. Normalized matrices require an
            # explicit artifact kind supplied by the caller; unknown fractional
            # units are not assumed to be counts.
            normalized = (
                isinstance(raw, dict) and raw.get("matrix_kind") == "normalized_true"
            )
            valid = np.isfinite(values.to_numpy()).all() and (values >= 0).all().all()
            if normalized:
                totals = values.sum(axis=1).to_numpy()
                valid = (
                    valid
                    and (values <= 1).all().all()
                    and np.all(np.isclose(totals, 1) | np.isclose(totals, 0))
                )
            else:
                valid = valid and (values % 1 == 0).all().all()
            if valid:
                values.insert(0, "true_label", labels)
                if not normalized:
                    matrix = values[labels].to_numpy()
                    diagonal = np.diag(matrix)
                    failures = pd.DataFrame(
                        {
                            "label": labels,
                            "false_negatives": matrix.sum(axis=1) - diagonal,
                            "false_positives": matrix.sum(axis=0) - diagonal,
                        }
                    )
                    result.append(
                        Analysis(
                            "Detection failures by class",
                            failures,
                            "label",
                            "false_negatives",
                        )
                    )
                result.insert(
                    0,
                    Analysis(
                        "Confusion matrix (row-normalized)"
                        if normalized
                        else "Confusion matrix (raw counts)",
                        values,
                        "true_label",
                        "true_label",
                        "heatmap",
                        note="Rows are true classes; columns are predicted classes. Values retain the producer's original units.",
                    ),
                )
    return result
