"""Reconcile producer-published task plans with one observation source."""

import hashlib
import json
from pathlib import PurePosixPath

import pandas as pd

from Dashboards.readers import ArtifactError, read_bytes
from Dashboards.research.coverage import coverage
from Dashboards.research.identity import canonical_observations
from utils.stacking.statistics_analysis import metric_value
from utils.stacking.statistics_cache import parse_logical_run_filename

MAX_PLAN_BYTES = 16 * 1024**2


def compatible_plan_paths(artifacts, source_path):
    """Find producer plans beside the selected Stacking result root."""
    source = PurePosixPath(source_path)
    if source.parent.name.casefold() == "cache_results":
        base = source.parent.parent
    elif source.name == "Observations.csv" and "statistics" in {part.casefold() for part in source.parts}:
        base = source.parents[2] if source.parent.name.casefold() == "within_runs" else source.parents[1]
    else:
        return []
    folder = base / "Dashboard_Plans"
    return sorted(
        item.path
        for item in artifacts
        if item.kind == "json" and PurePosixPath(item.path).parent == folder and item.path.endswith(".plan_meta.json")
    )


def reconcile_plan(plan, observations, *, source_path):
    """Return exact status for a plan's declared run and unknown outside it."""
    if (
        not isinstance(plan, dict)
        or plan.get("schema_version") != 1
        or plan.get("plan_kind") != "runtime_stacking_plan"
    ):
        raise ArtifactError("Unsupported producer plan schema")
    family, run, mode = (plan.get(name) for name in ("cache_family", "experiment_run", "execution_mode"))
    if (
        not isinstance(family, str)
        or not family
        or type(run) is not int
        or run < 1
        or mode not in {"combined_files", "separate_files"}
    ):
        raise ArtifactError("Invalid producer plan scope")
    records = plan.get("records")
    if not isinstance(records, list) or not records:
        raise ArtifactError("Producer plan contains no explicit tasks")
    if any(
        not isinstance(record, dict)
        or record.get("cache_family") != family
        or record.get("experiment_run") != run
        or not isinstance(record.get("cache_identity"), list)
        or len(record["cache_identity"]) != 8
        or record["cache_identity"][0] != mode
        or type(record.get("skip")) is not bool
        for record in records
    ):
        raise ArtifactError("Producer plan records contradict declared scope")
    source = PurePosixPath(source_path)
    dataset_reference = plan.get("dataset_reference")
    if dataset_reference is not None:
        if not isinstance(dataset_reference, str) or not dataset_reference.strip():
            raise ArtifactError("Invalid producer plan dataset reference")
        source_prefix = source.parts[
            : next((index for index, part in enumerate(source.parts) if part.casefold() == "stacking"), 0)
        ]
        reference_parts = PurePosixPath(dataset_reference).parts
        if not source_prefix or tuple(reference_parts[-len(source_prefix) :]) != source_prefix:
            raise ArtifactError("Producer plan dataset reference differs from selected source")
    if source.parent.name.casefold() == "cache_results":
        parsed = parse_logical_run_filename(source.name)
        if parsed is None or parsed[0] != family:
            raise ArtifactError("Producer plan family differs from selected cache")
    elif source.name != "Observations.csv":
        raise ArtifactError("Unsupported observation source for producer plan")
    frame = pd.DataFrame(observations)
    canonical = canonical_observations(frame)
    if len(canonical) != len(frame):
        raise ArtifactError("Observation source lacks unambiguous canonical identities")
    scoped = [row for row in canonical if row["cache_family"] == family and row["experiment_run"] == run]
    if any(row["execution_mode"] != mode for row in scoped):
        raise ArtifactError("Observation execution mode contradicts producer plan")
    # The shared coverage contract rejects duplicate plan identities and validates each record.
    declared = coverage(records, pd.DataFrame(scoped, columns=frame.columns)).to_dict("records")
    observed = {(row["cache_family"], row["cache_identity"], row["experiment_run"]): row for row in scoped}
    result = []
    for item, record in zip(declared, records):
        key = (item["cache_family"], item["cache_identity"], item["experiment_run"])
        row = observed.pop(key, None)
        identity = json.loads(item["cache_identity"])
        if record.get("resource_pending"):
            row = None  # No compatible observation for this snapshot, including historical same-key results.
        # A planner skip is an eligibility decision, not evidence of runtime failure.
        status = (
            "completed"
            if row is not None and metric_value(row, "weighted_f1_score") is not None
            else (
                "missing_metric" if row is not None else "planner_skipped" if record["skip"] else "planned_not_observed"
            )
        )
        result.append(
            {
                **item,
                "status": status,
                "plan_eligible": not record["skip"],
                "model_name": identity[7],
                "feature_set": identity[6],
                "hyperparameter_mode": identity[5],
                "augmentation_ratio": identity[3],
                "source_artifact": row.get("source_artifact") if row else None,
                "source_row": row.get("source_row") if row else None,
            }
        )
    for key, row in observed.items():
        identity = json.loads(key[1])
        result.append(
            {
                "cache_family": key[0],
                "cache_identity": key[1],
                "experiment_run": key[2],
                "status": "out_of_plan",
                "plan_eligible": None,
                "model_name": identity[7],
                "feature_set": identity[6],
                "hyperparameter_mode": identity[5],
                "augmentation_ratio": identity[3],
                "source_artifact": row.get("source_artifact"),
                "source_row": row.get("source_row"),
            }
        )
    eligible = sum(not record["skip"] for record in records)
    complete = sum(row["plan_eligible"] is True and row["status"] == "completed" for row in result)
    return {
        "rows": result,
        "plan_run": run,
        "plan_family": family,
        "eligible": eligible,
        "completed_eligible": complete,
        "coverage": complete / eligible if eligible else None,
        "outside_plan_runs": sorted(
            {
                row["experiment_run"]
                for row in canonical
                if row["cache_family"] == family and row["experiment_run"] != run
            }
        ),
    }


def load_plan_reconciliation(root, plan_path, source_path, observations):
    """Bind a stable plan file to its sibling observation root."""
    if plan_path not in compatible_plan_paths(
        [type("PlanArtifact", (), {"kind": "json", "path": plan_path})()], source_path
    ):
        raise ArtifactError("Producer plan and observations have different result roots")
    first = read_bytes(root, plan_path, MAX_PLAN_BYTES)
    try:
        plan = json.loads(first)
    except (UnicodeError, ValueError) as exc:
        raise ArtifactError("Invalid producer plan JSON") from exc
    result = reconcile_plan(plan, observations, source_path=source_path)
    if read_bytes(root, plan_path, MAX_PLAN_BYTES) != first:
        raise ArtifactError("Producer plan changed during analysis; refresh")
    result["plan_path"] = plan_path
    result["plan_sha256"] = hashlib.sha256(first).hexdigest()
    result["published_utc"] = plan.get("published_utc")
    return result
