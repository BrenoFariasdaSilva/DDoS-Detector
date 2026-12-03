"""Trial-level optimization analytics from native HPO CSVs."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import valid_metric
from Dashboards.research.structured import payload
from Dashboards.research.parameter_importance import parameter_effects
from Dashboards.research.hpo_interactions import interaction_analyses


def hpo_analyses(frame, raw=None):
    """Keep trial histories separate by available optimization context."""
    required = {"trial_hash", "model_name", "feature_set", "f1_score", "timestamp_full"}
    if not required.issubset(frame.columns):
        return []
    data = frame.copy()
    scores, valid = valid_metric(data.f1_score)
    data["f1_score"] = scores.where(valid)
    data["timestamp_full"] = pd.to_datetime(data.timestamp_full, errors="coerce")
    dimensions = [
        column
        for column in (
            "model_name",
            "feature_set",
            "cv_method",
            "train_test_split_ratio",
            "n_features",
            "n_samples_train",
            "n_samples_test",
        )
        if column in data
    ]
    result = []
    for index, (context, group) in enumerate(data.groupby(dimensions, dropna=False)):
        group = group.sort_values("timestamp_full").copy()
        if group.trial_hash.duplicated().any():
            continue  # Conflicting or duplicate trial evidence is not a repeated trial.
        group["recorded_trial"] = range(1, len(group) + 1)
        valid = group[
            group.f1_score.between(0, 1) & group.timestamp_full.notna()
        ].copy()
        valid["best_observed_f1"] = valid.f1_score.cummax()
        if "elapsed_time_s" in valid:
            valid["elapsed_time_s"] = pd.to_numeric(
                valid.elapsed_time_s, errors="coerce"
            )
            seconds = valid.elapsed_time_s
            if (
                seconds.notna().all()
                and (seconds >= 0).all()
                and (seconds < float("inf")).all()
            ):
                valid["cumulative_recorded_seconds"] = seconds.cumsum()
        label = f"{context} [{index}]"
        result.append(
            Analysis(
                f"Trial convergence — {label}",
                valid,
                "recorded_trial",
                "best_observed_f1",
                "line",
                note="Chronological persisted trial records; this is not an inferred Optuna trial number.",
            )
        )
        result.append(
            Analysis(
                f"Trial performance — {label}",
                valid,
                "recorded_trial",
                "f1_score",
                "scatter",
            )
        )
        result.append(
            Analysis(
                f"Best observed parameters — {label}", valid.nlargest(1, "f1_score")
            )
        )
        if "elapsed_time_s" in valid:
            result.append(
                Analysis(
                    f"Optimization cost — {label}",
                    valid,
                    "elapsed_time_s",
                    "f1_score",
                    "scatter",
                )
            )
        if "cumulative_recorded_seconds" in valid:
            result.append(
                Analysis(
                    f"Recorded trial cost versus best objective — {label}",
                    valid,
                    "cumulative_recorded_seconds",
                    "best_observed_f1",
                    "line",
                    note="Sum of valid recorded trial durations, not wall clock or all search costs.",
                )
            )
        result.extend(interaction_analyses(valid, label))
        params = []
        for _, row in valid.iterrows():
            value = payload(row.get("params"))
            if isinstance(value, dict):
                params.extend(
                    {
                        "parameter": name,
                        "value": str(item),
                        "f1_score": row.f1_score,
                        "trial_hash": row.trial_hash,
                    }
                    for name, item in value.items()
                )
        if params:
            table = pd.DataFrame(params)
            effects = parameter_effects(table)
            if not effects.empty:
                result.append(
                    Analysis(
                        f"Parameter association (eta squared) — {label}",
                        effects,
                        "parameter",
                        "eta_squared",
                        note="Unadjusted observed association among replicated values; confounding and adaptive search remain. Not Optuna fANOVA or causal importance.",
                    )
                )
            for parameter, observations in table.groupby("parameter"):
                result.append(
                    Analysis(
                        f"Parameter relationship: {parameter} — {label}",
                        observations,
                        "value",
                        "f1_score",
                        "box",
                        note="Observational association, not causal or Optuna importance.",
                    )
                )
        result.append(
            Analysis(
                f"Trial record availability — {label}",
                pd.DataFrame(
                    {
                        "state": [
                            "valid objective",
                            "missing or invalid objective/timestamp",
                        ],
                        "count": [len(valid), len(group) - len(valid)],
                    }
                ),
                "state",
                "count",
            )
        )
    return result
