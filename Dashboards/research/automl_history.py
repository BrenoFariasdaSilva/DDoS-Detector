"""Analyze actual Optuna history exports without re-running an optimizer."""

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number, valid_metric


def search_history_analyses(frame):
    required = {"trial_number", "value", "state", "duration_s"}
    if not required.issubset(frame.columns) or frame.empty:
        return []
    data = frame.copy()
    numbers, valid = valid_metric(data.trial_number, counts=True)
    if not valid.all() or numbers.duplicated().any():
        raise ValueError("Invalid or duplicate AutoML trial number")
    data["trial_number"] = numbers.astype(int)
    data = data.sort_values("trial_number")
    states = {"COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING"}
    if not data.state.isin(states).all():
        raise ValueError("Unknown Optuna trial state")
    scores, valid = valid_metric(data.value)
    data["value"] = scores.where(valid)
    data["duration_s"] = data.duration_s.map(lambda value: metric_number("duration_s", value))
    completed = data.loc[data.state.eq("COMPLETE") & data.value.notna()].copy()
    completed["best_recorded_objective"] = completed.value.cummax()
    output = [
        Analysis(
            "AutoML recorded trial states",
            data.state.value_counts().rename_axis("state").reset_index(name="trials"),
            "state",
            "trials",
        ),
        Analysis(
            "AutoML search convergence",
            completed,
            "trial_number",
            "best_recorded_objective",
            "line",
            note=(
                "Optuna COMPLETE denotes the recorded study state, not proof of successful model evaluation; legacy"
                " objectives may return zero on failure."
            ),
        ),
        Analysis(
            "AutoML recorded trial duration",
            data.dropna(subset=["duration_s"]),
            "trial_number",
            "duration_s",
            "scatter",
            "state",
        ),
    ]
    if "model_name" in completed:
        output.append(
            Analysis(
                "AutoML observed objective by candidate model",
                completed,
                "model_name",
                "value",
                "box",
            )
        )
    return output
