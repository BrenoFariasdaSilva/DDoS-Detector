"""Scope-bound automatic coverage of producer-published plans."""

from pathlib import PurePosixPath

from Dashboards.research.coverage import coverage


def same_plan_scope(plan_path, observation_path):
    """Bind plans to the same Stacking output root, never solely to a basename."""
    plan = PurePosixPath(plan_path)
    observation = PurePosixPath(observation_path)
    return (
        plan.parent.name == "Dashboard_Plans"
        and observation.name == "Observations.csv"
        and observation.parent.name == "Within_Runs"
        and observation.parent.parent.name == "Statistics"
        and plan.parent.parent == observation.parent.parent.parent
    )


def runtime_coverage(plan, observations, plan_path, observation_path):
    """Require versioned scope evidence before reporting pending combinations."""
    if not same_plan_scope(plan_path, observation_path):
        raise ValueError("Runtime plan and observations have different source roots")
    if (
        not isinstance(plan, dict)
        or plan.get("schema_version") != 1
        or plan.get("plan_kind") != "runtime_stacking_plan"
    ):
        raise ValueError("Unsupported runtime plan schema")
    family, run, mode = (
        plan.get(key) for key in ("cache_family", "experiment_run", "execution_mode")
    )
    if (
        not isinstance(family, str)
        or not family
        or type(run) is not int
        or run < 1
        or mode not in {"combined_files", "separate_files"}
    ):
        raise ValueError("Invalid runtime plan scope")
    records = plan.get("records")
    if not isinstance(records, list) or any(
        not isinstance(row, dict)
        or row.get("cache_family") != family
        or row.get("experiment_run") != run
        or not isinstance(row.get("cache_identity"), list)
        or not row["cache_identity"]
        or row["cache_identity"][0] != mode
        for row in records
    ):
        raise ValueError("Plan records do not match declared runtime scope")
    if not {"cache_family", "execution_mode"}.issubset(observations.columns):
        raise ValueError("Observation report lacks scope metadata")
    scoped = observations[
        (observations.cache_family == family) & (observations.execution_mode == mode)
    ]
    if scoped.empty:
        raise ValueError("No observations establish the declared runtime plan scope")
    result = coverage(records, scoped)
    # The plan is a persisted snapshot, not live process telemetry.
    result["plan_published_utc"] = plan.get("published_utc")
    return result
