"""Offline Optuna fANOVA on exact persisted trial distribution contracts."""

from collections import defaultdict

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number


def study_metadata_analyses(frame, raw=None):
    if not isinstance(raw, dict) or raw.get("study_kind") != "automl_optuna":
        return []
    return [
        Analysis(
            "Persisted Optuna complete-trial metadata",
            pd.DataFrame(raw.get("complete_trials", [])),
            note="Recorded COMPLETE objectives can include legacy failure fallbacks. Distributions are native Optuna evidence; use the fANOVA family explicitly to compute importance.",
        )
    ]


def fanova_analyses(frame, raw=None):
    """Reconstruct bounded in-memory studies by identical distribution sets.

    No training classifier is executed. A model-based estimate is not causal.
    """
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != 1
        or raw.get("study_kind") != "automl_optuna"
    ):
        return []
    import optuna
    from optuna.distributions import json_to_distribution
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances

    trials = raw.get("complete_trials")
    direction = raw.get("direction")
    if (
        direction not in {"maximize", "minimize"}
        or not isinstance(trials, list)
        or len(trials) > 1000
    ):
        raise ValueError("Invalid or excessive Optuna metadata")
    groups = defaultdict(list)
    seen = set()
    for trial in trials:
        if (
            not isinstance(trial, dict)
            or type(trial.get("trial_number")) is not int
            or trial["trial_number"] < 0
            or trial["trial_number"] in seen
        ):
            raise ValueError("Invalid or duplicate Optuna trial number")
        seen.add(trial["trial_number"])
        params, distributions = trial.get("params"), trial.get("distributions")
        score = metric_number("f1_score", trial.get("value"))
        if (
            not isinstance(params, dict)
            or not isinstance(distributions, dict)
            or not 1 <= len(params) <= 12
            or set(params) != set(distributions)
            or score is None
            or not all(
                isinstance(name, str) and isinstance(value, str)
                for name, value in distributions.items()
            )
        ):
            raise ValueError("Invalid trial distributions or objective")
        key = tuple(sorted(distributions.items()))
        groups[key].append((params, score))
    output = []
    # Bound total fitted surrogate models per rerun; do not silently truncate trials.
    eligible = [
        (key, rows)
        for key, rows in groups.items()
        if len(rows) >= 20 and len({score for _, score in rows}) > 1
    ]
    if len(eligible) > 8:
        raise ValueError("Too many eligible conditional distribution contexts")
    for index, (key, rows) in enumerate(eligible, 1):
        distribution = {name: json_to_distribution(value) for name, value in key}
        if not any(not value.single() for value in distribution.values()):
            continue
        study = optuna.create_study(direction=direction)
        for params, score in rows:
            study.add_trial(
                optuna.trial.create_trial(
                    params=params, distributions=distribution, value=score
                )
            )
        evaluator = FanovaImportanceEvaluator(n_trees=32, max_depth=8, seed=0)
        try:
            importance = get_param_importances(study, evaluator=evaluator)
        except (RuntimeError, ValueError):
            continue
        if importance:
            data = pd.DataFrame(
                [
                    {
                        "parameter": name,
                        "importance": value,
                        "complete_trials": len(rows),
                    }
                    for name, value in importance.items()
                ]
            )
            output.append(
                Analysis(
                    f"Optuna fANOVA — distribution context {index}",
                    data,
                    "parameter",
                    "importance",
                    note="Offline surrogate model, exact persisted distribution context, deterministic evaluator seed. At least 20 COMPLETE objectives; conditional groups separated. Legacy zero fallbacks may remain; association, not causal or guaranteed generalizable importance.",
                )
            )
    return output
