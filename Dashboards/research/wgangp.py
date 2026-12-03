"""Synthetic-data quality, convergence and generation diagnostics."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import scalar_fields


def wgangp_analyses(frame, raw=None):
    """Interpret producer history steps and class-level quality reports."""
    result = []
    if isinstance(raw, dict):
        history = raw.get("metrics_history", raw)
        if isinstance(history, dict) and isinstance(history.get("steps"), list):
            arrays = {
                key: value
                for key, value in history.items()
                if isinstance(value, list) and len(value) == len(history["steps"])
            }
            data = pd.DataFrame(arrays)
            if "steps" in data:
                for metric in (
                    "loss_D",
                    "loss_G",
                    "gp",
                    "wasserstein",
                    "D_real",
                    "D_fake",
                ):
                    if metric in data:
                        result.append(
                            Analysis(
                                f"Training steps — {metric}",
                                data,
                                "steps",
                                metric,
                                "line",
                                note="Recorded training steps, not epochs.",
                            )
                        )
        classes = raw.get("classes", [])
        if (
            isinstance(classes, list)
            and classes
            and all(isinstance(row, dict) and "class" in row for row in classes)
        ):
            table = pd.DataFrame([scalar_fields(row) for row in classes])
            result.append(Analysis("Class quality and acceptance evidence", table))
            for metric in (
                "generated_rows",
                "sampled_rows",
                "reference_rows",
                "real_to_real_correlation_difference_mean",
                "effective_correlation_difference_limit",
            ):
                if metric in table:
                    result.append(
                        Analysis(f"Class quality — {metric}", table, "class", metric)
                    )
            quantiles = []
            for row in classes:
                for feature in row.get("feature_quantiles", []):
                    if not isinstance(feature, dict):
                        continue
                    levels, reference, generated = (
                        feature.get(key, [])
                        for key in ("levels", "reference", "generated")
                    )
                    if not (len(levels) == len(reference) == len(generated)):
                        continue
                    for level, real, fake in zip(levels, reference, generated):
                        quantiles.extend(
                            [
                                {
                                    "class": row["class"],
                                    "feature": feature.get("feature"),
                                    "quantile": level,
                                    "population": "reference",
                                    "value": real,
                                },
                                {
                                    "class": row["class"],
                                    "feature": feature.get("feature"),
                                    "quantile": level,
                                    "population": "generated",
                                    "value": fake,
                                },
                            ]
                        )
            if quantiles:
                for index, ((label, feature), group) in enumerate(
                    pd.DataFrame(quantiles).groupby(["class", "feature"])
                ):
                    result.append(
                        Analysis(
                            f"Real versus synthetic quantiles — {label}, {feature} [{index}]",
                            group,
                            "quantile",
                            "value",
                            "line",
                            "population",
                            "Persisted screening quantiles; not full distributions.",
                        )
                    )
        result.append(
            Analysis(
                "Generation metadata and provenance", pd.DataFrame([scalar_fields(raw)])
            )
        )
    if {"generated_num_samples", "generated_time_s"}.issubset(frame.columns):
        data = frame.copy()
        count = pd.to_numeric(data.generated_num_samples, errors="coerce")
        seconds = pd.to_numeric(data.generated_time_s, errors="coerce")
        data["samples_per_second"] = count.where(count >= 0) / seconds.where(
            seconds > 0
        )
        result.append(
            Analysis(
                "Generation throughput",
                data,
                "original_file" if "original_file" in data else None,
                "samples_per_second",
            )
        )
    return result
