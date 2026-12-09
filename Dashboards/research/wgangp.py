"""Synthetic-data quality, convergence and generation diagnostics."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import scalar_fields


def fidelity_analyses(history):
    """Render versioned epoch diagnostics separately from legacy step histories."""
    records = history.get("fidelity_epochs")
    if not isinstance(records, list):
        return []
    rows = []
    losses = []
    for record in records:
        if not isinstance(record, dict) or record.get("schema_version") != 1:
            continue
        epoch = record.get("epoch")
        objectives = record.get("objectives")
        if isinstance(objectives, dict):
            for objective, metrics in objectives.items():
                if (
                    isinstance(metrics, dict)
                    and {"activation_frequency", "mean_sampled_weighted_loss"} <= metrics.keys()
                ):
                    rows.append({"epoch": epoch, "objective": objective, **scalar_fields(metrics)})
        metrics = record.get("mean_sampled_losses")
        if isinstance(metrics, dict) and metrics:
            losses.append({"epoch": epoch, **scalar_fields(metrics)})
    result = []
    if rows:
        table = pd.DataFrame(rows)
        result.append(
            Analysis("Fidelity objective activation", table, "epoch", "activation_frequency", "line", "objective")
        )
        result.append(
            Analysis(
                "Sampled weighted fidelity loss",
                table,
                "epoch",
                "mean_sampled_weighted_loss",
                "line",
                "objective",
                "Losses use the configured log interval. Missing loss values indicate no observed contribution.",
            )
        )
    if losses:
        result.append(Analysis("Sampled epoch training losses and gradient norms", pd.DataFrame(losses)))
    return result


def wgangp_analyses(frame, raw=None):
    """Interpret producer history steps and class-level quality reports."""
    result = []
    if isinstance(raw, dict):
        history = raw.get("metrics_history", raw)
        if isinstance(history, dict) and isinstance(history.get("steps"), list):
            arrays = {
                key: value
                for key, value in history.items()
                if key != "fidelity_epochs" and isinstance(value, list) and len(value) == len(history["steps"])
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
        if isinstance(history, dict):
            result.extend(fidelity_analyses(history))
        classes = raw.get("classes", [])
        if isinstance(classes, list) and classes and all(isinstance(row, dict) and "class" in row for row in classes):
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
                    result.append(Analysis(f"Class quality — {metric}", table, "class", metric))
            quantiles = []
            for row in classes:
                for feature in row.get("feature_quantiles", []):
                    if not isinstance(feature, dict):
                        continue
                    levels, reference, generated = (
                        feature.get(key, []) for key in ("levels", "reference", "generated")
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
        result.append(Analysis("Generation metadata and provenance", pd.DataFrame([scalar_fields(raw)])))
    if {"generated_num_samples", "generated_time_s"}.issubset(frame.columns):
        data = frame.copy()
        count = pd.to_numeric(data.generated_num_samples, errors="coerce")
        seconds = pd.to_numeric(data.generated_time_s, errors="coerce")
        data["samples_per_second"] = count.where(count >= 0) / seconds.where(seconds > 0)
        result.append(
            Analysis(
                "Generation throughput",
                data,
                "original_file" if "original_file" in data else None,
                "samples_per_second",
            )
        )
    return result
