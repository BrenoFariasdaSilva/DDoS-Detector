"""Read-only, provisional capacity projections for the canonical recovery plan."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json

import psutil

from utils.stacking import phase_forecast as phases
from utils.stacking.run_budget import AdmissionError, Reservation, RunTask, cpu_claim, decide, probe
from utils.stacking.run_demand import POLICY, estimate_fit
from utils.stacking.run_resources import bind_resources, ensemble_group, sequence_groups, storage_paths
from utils.stacking.run_scheduler import _interpreter_bytes, _lane_cpus
from utils.stacking.run_selection import selected_run_ids


@dataclass
class Forecast:
    """Scientific recovery remains authoritative even when a resource probe is unavailable."""

    summary: dict
    candidates: list[RunTask]
    experiments: list[phases.Experiment] = field(default_factory=list)


def forecast(summary, records, tasks, maps, names, count, attacks, config, runtime) -> Forecast:
    """Estimate only confirmed misses. Neither historical variants nor unresolved matches are hits."""
    result = {
        k: summary[k]
        for k in ("dataset", "run", "eligible", "planned_recovered", "pending", "unresolved", "incompatible_tasks")
    }
    result.update(status="unknown", representatives=[], minimum_modeled_memory_bytes=None, plan="recheck")
    result.update(
        skipped=summary.get("skipped", 0), mode=summary.get("mode"), order=summary.get("forecast_order", "canonical")
    )
    output = Forecast(result, [])
    pending: list[dict] = []
    joined = []
    unresolved_reasons: list[str] = []
    for index, (task, detail) in enumerate(zip(tasks, records[: len(tasks)], strict=True)):
        if detail["status"] == "recovered":
            continue
        position = task.get("forecast_position", len(pending) + 1)
        experiment = phases.describe(task, detail, summary, attacks, runtime, index, position)
        output.experiments.append(experiment)
        row = experiment.row
        row.update(rows=count, classes=len(attacks) if attacks else None, width=len(names) or None)
        if task.get("forecast_excluded"):
            row.update(solo="excluded", solo_reason=task["forecast_excluded"])
        elif task.get("forecast_unresolved"):
            row.update(solo_reason=task["forecast_unresolved"])
            unresolved_reasons.append(task["forecast_unresolved"])
        elif detail["status"] != "unresolved":
            pending.append(task)
            joined.append(experiment)
    if not output.experiments and summary["plan_complete"]:
        result.update(status="cached", plan="no_evaluator")
        return output
    if output.experiments and all(x.row["solo"] == "excluded" for x in output.experiments):
        result.update(status="excluded", plan="no_evaluator")
        return output
    if not (pending and count and names and attacks):
        result["reason"] = (
            ", ".join(dict.fromkeys(unresolved_reasons))
            if unresolved_reasons and not pending
            else "population, class order, feature or HPO evidence incomplete"
        )
        return output
    bind_resources(pending, maps, runtime.serialize_effective_estimator_parameters)
    settings = config["stacking"].get("memory_management", {})
    spill = settings.get("spill_full_feature_arrays_after_full_eval", True)
    include_metadata = any(t["classifier_name"] in ("LSTM", "StackingClassifier") for t in pending)
    plan = [
        (t["feature_set"], t["hyperparameters_enabled"], t["augmentation_ratio"], t["classifier_name"]) for t in tasks
    ]
    groups = sequence_groups(plan) if include_metadata else set()
    for task, experiment in zip(pending, joined, strict=True):
        if task["classifier_name"] == "StackingClassifier" and "ensemble_parameters" not in task:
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
            sequence_group=(task["feature_set"], task["hyperparameters_enabled"], task["augmentation_ratio"]) in groups,
        )
        # Peak live demand, with source pages charged at preparation only.
        prepare = demand.preparation_bytes + demand.resident_bytes
        fit = demand.fit_bytes + demand.details["fit_resident_bytes"]
        demand.details.update(preparation_memory_bytes=prepare, fit_memory_bytes=fit)
        experiment.model(demand, config)
        if not summary["plan_complete"]:
            continue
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
    if not any(e.row["solo"] != "excluded" for entry in forecasts for e in entry.experiments):
        for entry in forecasts:
            phases.summarize(entry.summary, entry.experiments)
        return summaries
    parallel = (
        bool(selected_run_ids(config))
        and sum(any(e.row["scheduled_position"] for e in entry.experiments) for entry in forecasts) > 1
    )
    try:
        paths = storage_paths(reference, config, runtime)
        budget = probe(config, *paths)
        cpus = _lane_cpus(config, budget.cpus)
        # Sample visible native pools once. Spawned claims use configured
        # stage and estimator fan-out; inline adds this native pool floor.
        native = cpu_claim(RunTask(0, None, 0), {}, budget.cpus, spawned=False)
        overhead = _interpreter_bytes() if parallel else 0
    except (OSError, AdmissionError, psutil.Error, ValueError) as error:
        reason = f"probe unavailable ({type(error).__name__})"
        unavailable = phases.unavailable(reason)
        for entry in forecasts:
            entry.summary["observation"] = unavailable
            if entry.candidates:
                entry.summary["reason"] = reason
            for experiment in entry.experiments:
                if experiment.fit is not None:
                    experiment.row.update(solo_reason=reason)
                if parallel:
                    experiment.row.update(overlap="unknown")
            phases.summarize(entry.summary, entry.experiments)
        return summaries

    snapshot = phases.observation(budget, paths, native, overhead)
    anchors = []
    for entry in forecasts:
        entry.summary["observation"] = snapshot
        for experiment in entry.experiments:
            experiment.assess(budget, config, native)
        # The first projected standalone candidate is a fixed peer per run,
        # independent of the light/median/heavy examples and grid size.
        if parallel:
            ordered = sorted(
                (e for e in entry.experiments if e.row["scheduled_position"]), key=lambda e: e.row["scheduled_position"]
            )
            if ordered:
                anchors.append(next((e for e in ordered if e.row["solo"] in ("feasible", "conditional")), ordered[0]))
    for entry in forecasts:
        peer = next((e for e in anchors[:2] if e.row["run"] != entry.summary["run"]), None)
        for experiment in entry.experiments:
            if not experiment.row["scheduled_position"]:
                continue
            if peer is not None:
                experiment.pair(peer, budget, overhead)
            elif parallel:
                experiment.row["overlap"] = "unknown"
        phases.summarize(entry.summary, entry.experiments)

    # Keep v1's representative worker count and CPU convention unchanged.
    cpus = min(cpus, budget.cpus)
    parallel = bool(selected_run_ids(config)) and len(known) > 1
    overhead = overhead if parallel else 0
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
    runs = [dict(run) for run in runs]
    observations = {}
    ids: dict[tuple, str] = {}
    counts: Counter[str] = Counter()
    for entry in runs:
        counts.update(entry["forecast_counts"])
        snapshot = entry.pop("observation", None)
        if snapshot is not None:
            key = ids.setdefault((entry["mode"], entry["dataset"]), str(len(ids) + 1))
            entry["observation_id"] = key
            observations[key] = snapshot
    return dict(
        schema_version=1,
        forecast_schema=phases.SCHEMA,
        observations=observations,
        forecast_counts=dict(counts),
        overlap_assumptions=(
            "Compare each pending task against the first modeled solo candidate in another selected run "
            "(or its first planned task if none fits). Phase checks include both spawn costs and retained disk. "
            "Constrained means blocked in isolation under the snapshot. Queued means no modeled pair fits. "
            "Disk estimates cover preparation and fitting after staging, excluding the not-yet-observed snapshot "
            "and outputs from preceding tasks. Neither a refusal nor a grant predicts future availability."
        ),
        policy=POLICY,
        selected_run_ids=list(targets),
        runs=runs,
        assumptions=(
            "Recorded population and attack labels, float64, requested quotas, configured spill. "
            "Column layout is unverified, so allow a dense source copy until the runtime confirms column gathering. "
            "Synthetic pool size is unknown. Requested quotas do not measure resident pool metadata. "
            "Candidate supply, live dtypes, accelerator capacity and future headroom unverified. "
            "Light, median and heavy examples are illustrative, not execution order or authorization."
        ),
    )


def csv_rows(result):
    """Append projections to each original detail row, preserving its order and multiplicity."""
    resources = result["resources"]
    details = iter(result["details"])
    written = set()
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
        extra.update(forecast_schema=phases.SCHEMA, forecast_policy=resources["policy"])
        by_index = {row["detail_index"]: row for row in projection["experiments"]}
        snapshot = projection.get("observation_id")
        for index in range(scientific["eligible"] + scientific["historical_variants"]):
            output = {**next(details), **extra, "forecast_observation_id": snapshot}
            if snapshot and snapshot not in written:
                output["forecast_observation"] = json.dumps(resources["observations"][snapshot], separators=(",", ":"))
                written.add(snapshot)
            if index in by_index:
                output.update(phases.csv_values(by_index[index]))
            yield output


def print_observations(resources: dict) -> None:
    """Emit one compact capacity line per dataset scope, not one probe per task."""
    for key, observation in resources["observations"].items():
        prefix = f"  Scope {key} | {observation['timestamp_utc']} | {observation['policy']}"
        if "reason" in observation:
            print(f"{prefix} | {observation['reason']}")
            continue
        evidence = observation["evidence"]
        threshold = evidence.get("threshold_percent", "unknown")
        groups = len(evidence.get("cgroups", ()))
        accelerator = observation["available_accelerator_bytes"]
        print(
            f"{prefix} | RAM={observation['available_memory_bytes']} bytes | threshold={threshold}% "
            f"| cgroups={groups} | CPUs={observation['available_cpus']} "
            f"| scratch={observation['available_scratch_bytes']} bytes "
            f"| accelerator bytes={accelerator if accelerator is not None else 'unknown'}"
        )


def print_coverage(entry: dict) -> None:
    """Show the first planned group and resource extremes without printing every row."""
    scope = entry.get("observation_id", "unobserved")
    print(f"    Forecast scope {scope} {entry['forecast_counts']} | overlap={entry['overlap_counts']}")
    first = entry["first_planned_global_id"]
    if first is not None:
        task = next(row for row in entry["experiments"] if row["global_id"] == first)
        print(
            f"    First ({entry['order']}) #{first} {task['feature_set']} / {task['classifier']} "
            f"HP={task['hyperparameters_enabled']} ratio={task['augmentation_ratio'] or 0} "
            f"| phase={task.get('limiting_phase', 'unknown')} | {task['solo_reason'] or task['solo']} "
            f"| first modeled solo candidate={entry['first_solo_candidate_global_id']}"
        )
    if entry["maxima"]:
        print(
            "    Peaks: "
            + " | ".join(f"{key}={item['bytes']} (#{item['global_id']})" for key, item in entry["maxima"].items())
        )
