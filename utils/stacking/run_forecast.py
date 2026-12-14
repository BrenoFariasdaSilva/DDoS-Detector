"""Read-only, provisional capacity projections for the canonical recovery plan."""

from __future__ import annotations

from dataclasses import dataclass
import json

from utils.stacking.run_budget import AdmissionError, Reservation, RunTask, decide, probe
from utils.stacking.run_demand import POLICY, estimate_fit
from utils.stacking.run_resources import bind_resources, ensemble_group, storage_paths
from utils.stacking.run_scheduler import _interpreter_bytes, _lane_cpus
from utils.stacking.run_selection import selected_run_ids


@dataclass
class Forecast:
    """Scientific recovery remains authoritative even when a resource probe is unavailable."""

    summary: dict
    candidates: list[RunTask]


def forecast(summary, records, tasks, maps, names, count, attacks, config, runtime) -> Forecast:
    """Estimate only confirmed misses. Neither historical variants nor unresolved matches are hits."""
    result = {
        k: summary[k]
        for k in ("dataset", "run", "eligible", "planned_recovered", "pending", "unresolved", "incompatible_tasks")
    }
    result.update(status="unknown", representatives=[], minimum_modeled_memory_bytes=None, plan="recheck")
    pending = [task for task, row in zip(tasks, records) if row["status"] in ("pending", "incompatible")]
    output = Forecast(result, [])
    if not pending and not result["unresolved"] and summary["plan_complete"]:
        result.update(status="cached", plan="no_evaluator")
        return output
    if not (count and names and attacks) or not summary["plan_complete"]:
        result["reason"] = "population, class order, feature or HPO evidence incomplete"
        return output
    bind_resources(pending, maps, runtime.serialize_effective_estimator_parameters)
    settings = config["stacking"].get("memory_management", {})
    spill = settings.get("spill_full_feature_arrays_after_full_eval", True)
    include_metadata = any(t["classifier_name"] in ("LSTM", "StackingClassifier") for t in pending)
    plan = [
        (t["feature_set"], t["hyperparameters_enabled"], t["augmentation_ratio"], t["classifier_name"]) for t in tasks
    ]
    for task in pending:
        if task["classifier_name"] == "StackingClassifier":
            ensemble_group(task, plan, maps, config, runtime)
        demand = estimate_fit(
            task,
            rows=count,
            width=len(names),
            classes=len(attacks),
            config=config,
            preliminary=True,
            disk_backed=spill,
            include_metadata=include_metadata,
        )
        # Peak live demand, with source pages charged at preparation only.
        prepare = demand.preparation_bytes + demand.resident_bytes
        fit = demand.fit_bytes + demand.details["fit_resident_bytes"]
        demand.details.update(preparation_memory_bytes=prepare, fit_memory_bytes=fit)
        output.candidates.append(
            RunTask(
                summary["run"],
                None,
                demand.private_bytes,
                demand.scratch_bytes,
                resident_bytes=max(prepare, fit) - demand.private_bytes,
                accelerator_bytes=demand.accelerator_bytes,
                details=demand.details,
            )
        )
    output.candidates.sort(key=lambda t: t.private_bytes + t.resident_bytes)
    return output


def project(forecasts: list[Forecast], reference, config, runtime) -> list[dict]:
    """Compare representative peaks to one capacity observation for this dataset."""
    summaries = [entry.summary for entry in forecasts]
    known = [entry for entry in forecasts if entry.candidates]
    if not known:
        return summaries
    try:
        budget = probe(config, *storage_paths(reference, config, runtime))
        cpus = min(budget.cpus, _lane_cpus(config, budget.cpus))
        parallel = bool(selected_run_ids(config)) and len(known) > 1
        overhead = _interpreter_bytes() if parallel else 0
    except (OSError, AdmissionError) as error:
        for entry in known:
            entry.summary["reason"] = f"probe unavailable ({type(error).__name__})"
        return summaries
    peers: list[Reservation] = []
    for entry in known:
        summary, tasks = entry.summary, entry.candidates
        light = tasks[0]
        summary.update(
            minimum_modeled_memory_bytes=light.private_bytes + light.resident_bytes,
            worker_overhead_bytes=overhead,
            evidence=budget.evidence,
        )
        for position in sorted({0, len(tasks) // 2, len(tasks) - 1}):
            candidate = tasks[position]
            decision = decide(candidate, budget=budget, cpus=cpus)
            decision.pop("evidence")
            summary["representatives"].append(decision)
        solo = summary["representatives"][0]
        if not solo["allowed"]:
            summary.update(status="constrained", reason=solo["reason"], plan="recheck_after_staging")
        elif not parallel:
            summary.update(status="preliminary", plan="inline" if selected_run_ids(config) else "legacy_sequential")
        else:
            trial = decide(light, budget=budget, cpus=cpus, overhead=overhead, active=peers)
            if trial["allowed"]:
                peers.append(Reservation(light, overhead))
                summary.update(status="preliminary", plan="worker")
            else:
                spawned = decide(light, budget=budget, cpus=cpus, overhead=overhead)
                summary.update(
                    status="preliminary",
                    plan="queued" if spawned["allowed"] else "inline_fallback",
                    reason=trial["reason"],
                )
    for entry in known:
        entry.summary["modeled_concurrent_workers"] = len(peers)
    return summaries


def report(targets, runs) -> dict:
    """Keep volatile observations separate from stable scientific recovery fields."""
    return dict(
        schema_version=1,
        policy=POLICY,
        selected_run_ids=list(targets),
        runs=runs,
        assumptions=(
            "Recorded population and attack labels, float64, requested quotas, configured spill. "
            "Candidate supply, live dtypes, accelerator capacity and future headroom unverified. "
            "Light, median and heavy examples are illustrative, not execution order or authorization."
        ),
    )


def csv_rows(result):
    """Append projections to each original detail row, preserving its order and multiplicity."""
    resources = result["resources"]
    details = iter(result["details"])
    for scientific, projection in zip(result["runs"], resources["runs"], strict=True):
        light = projection["representatives"][:1]
        extra = dict(
            resource_schema=resources["schema_version"],
            dataset=scientific["dataset"],
            selected_ids=json.dumps(resources["selected_run_ids"]),
            eligible=scientific["eligible"],
            planned_recovered=scientific["planned_recovered"],
            pending=scientific["pending"],
            resource_status=projection["status"],
            expected_plan=projection["plan"],
            minimum_modeled_memory_bytes=projection["minimum_modeled_memory_bytes"],
            limiting_reason=projection.get("reason", ""),
            example_phase_bytes=json.dumps(light[0]["details"]["phase_bytes"] if light else None),
        )
        for _ in range(scientific["eligible"] + scientific["historical_variants"]):
            yield {**next(details), **extra}
