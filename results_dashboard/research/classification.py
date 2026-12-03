"""Per-class reports and labelled confusion matrix transformations."""

import pandas as pd

from results_dashboard.research.contracts import Analysis

RESERVED = {"accuracy", "macro avg", "weighted avg", "micro avg", "samples avg"}


def classification_analyses(frame, raw=None):
    """Only accept actual classification report and matrix schemas."""
    result = []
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
        for metric in ("precision", "recall", "f1-score", "support"):
            data[metric] = pd.to_numeric(data[metric], errors="coerce")
            result.append(Analysis(f"Per-class {metric}", data.copy(), "label", metric))
    if "true_label" in frame:
        labels = frame.true_label.astype(str).tolist()
        columns = [column for column in frame if column != "true_label"]
        if len(set(labels)) == len(labels) and set(labels) == set(columns):
            values = frame[labels].apply(pd.to_numeric, errors="coerce")
            if values.notna().all().all() and (values >= 0).all().all():
                values.insert(0, "true_label", labels)
                result.append(
                    Analysis(
                        "Confusion matrix (persisted values)",
                        values,
                        "true_label",
                        "true_label",
                        "heatmap",
                        note="Rows are true classes; columns are predicted classes. Values retain the producer's original units.",
                    )
                )
    return result
