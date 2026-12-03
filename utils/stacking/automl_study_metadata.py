"""Persist native Optuna trial distributions for downstream, offline importance analysis."""

import math
from pathlib import Path
from uuid import uuid4

from utils.dashboard_metadata import publish_metadata


def publish_study_trials(study, history_path):
    """Keep complete scalar objectives and exact distributions; never refit in the producer."""
    try:
        from optuna.distributions import distribution_to_json

        if len(study.directions) != 1 or len(study.trials) > 1000:
            return False
        records = []
        for trial in study.trials:
            if (
                trial.state.name != "COMPLETE"
                or trial.value is None
                or not math.isfinite(float(trial.value))
                or not 0 <= float(trial.value) <= 1
            ):
                continue
            if (
                not trial.params
                or len(trial.params) > 12
                or set(trial.params) != set(trial.distributions)
            ):
                continue
            records.append(
                {
                    "trial_number": trial.number,
                    "value": float(trial.value),
                    "params": trial.params,
                    "distributions": {
                        name: distribution_to_json(distribution)
                        for name, distribution in trial.distributions.items()
                    },
                }
            )
        if not records:
            return False
        event = uuid4().hex
        path = Path(history_path)
        return publish_metadata(
            path.with_name(f"{path.stem}.{event}.optuna_study_meta.json"),
            {
                "schema_version": 1,
                "event_id": event,
                "study_kind": "automl_optuna",
                "direction": study.directions[0].name.lower(),
                "complete_trials": records,
                "all_trial_count": len(study.trials),
            },
        )
    except Exception:
        return False
