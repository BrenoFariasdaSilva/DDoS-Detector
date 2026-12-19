"""Project individual phase grants from one immutable, read-only budget snapshot."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from typing import Any

from utils.stacking.cache_identity import build_resume_cache_key
from utils.stacking.run_artifacts import requires_exclusive_fit
from utils.stacking.run_budget import Reservation, RunBudget, RunTask, cpu_claim, decide
from utils.stacking.run_demand import FitDemand, POLICY

SCHEMA = 2
DIMENSIONS = (
    "rows",
    "classes",
    "width",
    "selected_width",
    "original_train_rows",
    "train_rows",
    "test_rows",
    "synthetic_rows",
    "synthetic_quota",
    "quota_source",
    "dtype",
    "synthetic_dtype",
    "fit_dtype",
)
BREAKDOWN = (
    "phase_bytes",
    "model_workspace_bytes",
    "live_fit_bytes",
    "metadata_bytes",
    "metadata_source",
    "split_disk_bytes",
    "ratio_disk_bytes",
    "spill_disk_bytes",
    "source_spill_bytes",
    "selected_spill_bytes",
    "pca_replay_bytes",
    "original_resident_bytes",
    "candidate_resident_bytes",
    "column_gather",
    "gather_workspace_bytes",
    "retained_model_bytes",
    "forest_cast_disk_bytes",
    "future_fit_disk_bytes",
    "output_bytes",
    "persistent_output_bytes",
    "forest_archive_bytes",
    "forest_storage",
    "preparation_peak_phase",
    "fit_peak_phase",
)
CSV_FIELDS = (
    "detail_index",
    "global_id",
    "identity",
    "identity_complete",
    "classifier",
    "seed",
    "scheduled_position",
    "cache_status",
    "confidence",
    "solo",
    "overlap",
    "limiting_phase",
    "solo_reason",
    "peer_run",
    "peer_global_id",
    "overlap_checks",
    "lane_cpus",
    "prepare_cpus",
    "fit_cpus",
    "oversubscribed",
    "peak_scratch_inodes",
    "peak_output_inodes",
    "exclusive_fit",
    "device",
    "accelerator_bytes",
    "peak_memory_bytes",
    "preparation_private_bytes",
    "preparation_shared_bytes",
    "preparation_scratch_bytes",
    "fit_private_bytes",
    "fit_shared_bytes",
    "fit_scratch_bytes",
    "peak_disk_bytes",
    *DIMENSIONS,
    "breakdown",
)


def unavailable(reason: str) -> dict:
    """Record a failed attempt without supplying a fabricated fallback budget."""
    return {"policy": POLICY, "timestamp_utc": datetime.now(UTC).isoformat(), "reason": reason}


def observation(budget: RunBudget, paths: tuple, cpus: int, overhead: int) -> dict:
    """Describe one dataset-level observation; never probe a device or initialize a GPU context here."""
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "policy": POLICY,
        "evidence": budget.evidence,
        "available_memory_bytes": budget.memory_bytes,
        "scratch_path": str(paths[0]),
        "output_path": str(paths[1]),
        "available_scratch_bytes": budget.scratch_bytes,
        "available_output_bytes": budget.output_bytes,
        "output_shares_scratch": budget.output_bytes is None,
        "available_accelerator_bytes": budget.accelerator_bytes,
        "available_cpus": budget.cpus,
        "worker_limit": budget.max_workers,
        "inline_native_cpus": cpus,
        "worker_overhead_bytes": overhead,
    }


@dataclass
class Experiment:
    """Keep the claim and report joined by the original eligible task position."""

    row: dict[str, Any]
    prepare: RunTask | None = None
    fit: RunTask | None = None

    def model(self, demand: FitDemand, config: dict) -> None:
        """Represent both grants against pre-staging free space, including retained files once."""
        details = demand.details
        run = self.row["run"]
        self.prepare = RunTask(
            run,
            None,
            demand.preparation_bytes,
            demand.preparation_scratch_bytes,
            resident_bytes=demand.resident_bytes,
            details={**details, "phase": "prepare", "output_bytes": 0},
        )
        self.fit = RunTask(
            run,
            None,
            demand.fit_bytes,
            demand.fit_scratch_bytes,
            resident_bytes=details["fit_resident_bytes"],
            accelerator_bytes=demand.accelerator_bytes,
            # The forecast precedes staging. Include still-retained spill files
            # and the future fit lock in the same projected filesystem state.
            details={**details, "phase": "forecast_fit"},
        )
        self.row.update(
            confidence=details["confidence"],
            device=details["device"],
            exclusive_fit=requires_exclusive_fit(self.row["classifier"], config),
            accelerator_bytes=demand.accelerator_bytes,
            preparation_private_bytes=self.prepare.private_bytes,
            preparation_shared_bytes=self.prepare.resident_bytes,
            preparation_scratch_bytes=self.prepare.scratch_bytes,
            fit_private_bytes=self.fit.private_bytes,
            fit_shared_bytes=self.fit.resident_bytes,
            fit_scratch_bytes=self.fit.scratch_bytes,
            peak_memory_bytes=max(details["preparation_memory_bytes"], details["fit_memory_bytes"]),
            peak_disk_bytes=max(self.prepare.scratch_bytes, self.fit.scratch_bytes),
            breakdown={key: details[key] for key in BREAKDOWN if key in details},
            **{key: details[key] for key in DIMENSIONS if key in details},
        )

    def assess(self, budget: RunBudget, config: dict, native: int) -> None:
        """Separate a modeled isolated refusal from transient worker contention."""
        row = self.row
        if self.prepare is None or self.fit is None:
            return
        prepare_cpus = cpu_claim(self.prepare, config, budget.cpus, spawned=True)
        fit_cpus = cpu_claim(self.fit, config, budget.cpus, spawned=True)
        prep = decide(self.prepare, budget=budget, cpus=max(native, prepare_cpus))
        fit = decide(self.fit, budget=budget, cpus=max(native, fit_cpus))
        row.update(
            lane_cpus=max(native, prepare_cpus, fit_cpus),
            prepare_cpus=prepare_cpus,
            fit_cpus=fit_cpus,
            oversubscribed=prep["oversubscribed"] or fit["oversubscribed"],
            peak_scratch_inodes=max(prep["required_scratch_inodes"], fit["required_scratch_inodes"]),
            peak_output_inodes=max(prep["required_output_inodes"], fit["required_output_inodes"]),
        )
        if row["confidence"] == "unknown":
            row.update(solo_reason="unknown demand")
            return
        reason = prep["reason"] or fit["reason"]
        prep_peak = not prep["allowed"] or (
            fit["allowed"] and prep["required_memory_bytes"] >= fit["required_memory_bytes"]
        )
        phase = "preparation_peak_phase" if prep_peak else "fit_peak_phase"
        status = "feasible"
        if reason == "accelerator capacity unknown":
            status = "conditional" if row["device"] == "auto" else "unknown"
        elif reason:
            status = "constrained"
        elif row["quota_source"] == "requested_bound":
            status, reason = "conditional", "candidate supply unverified"
        row.update(solo=status, solo_reason=reason, limiting_phase=row["breakdown"][phase])

    def pair(self, peer: Experiment, budget: RunBudget, overhead: int) -> None:
        """Evaluate four phase combinations against one selected peer, never all pairs."""
        row = self.row
        row.update(peer_run=peer.row["run"], peer_global_id=peer.row["global_id"])
        if row["solo"] in ("unknown", "excluded") or peer.row["solo"] in ("unknown", "excluded"):
            row["overlap"] = "unknown"
            return
        if "constrained" in (row["solo"], peer.row["solo"]):
            row["overlap"] = "solo_constrained"
            return
        checks = {}
        for own_name, own in (("prepare", self.prepare), ("fit", self.fit)):
            for other_name, other in (("prepare", peer.prepare), ("fit", peer.fit)):
                assert own is not None and other is not None
                decision = decide(
                    own,
                    budget=budget,
                    cpus=row[f"{own_name}_cpus"],
                    overhead=overhead,
                    active=[Reservation(other, overhead, cpus=peer.row[f"{other_name}_cpus"])],
                )
                reason = decision["reason"]
                if own_name == other_name == "fit" and (row["exclusive_fit"] or peer.row["exclusive_fit"]):
                    reason = "exclusive fit"
                # A peer with unobserved VRAM cannot be treated as an authorized participant.
                if not reason and other.accelerator_bytes and budget.accelerator_bytes is None:
                    reason = "accelerator capacity unknown"
                checks[f"{own_name}+{other_name}"] = reason or "feasible"
        outcomes = set(checks.values())
        if outcomes == {"feasible"}:
            status = "conditional" if "conditional" in (row["solo"], peer.row["solo"]) else "feasible"
        elif "feasible" in outcomes:
            status = "staggered"
        elif "accelerator capacity unknown" in outcomes:
            status = "unknown"
        else:
            status = "queued"
        row.update(overlap=status, overlap_checks=checks)


def describe(task: dict, detail: dict, summary: dict, attacks, runtime, index: int, position: int | None) -> Experiment:
    """Use the evaluator's stable resume identity instead of a time-dependent experiment ID."""
    name = task["classifier_name"]
    mode = task["execution_mode"]
    key = build_resume_cache_key(
        mode,
        task.get("data_source_label", ""),
        task.get("experiment_mode", "original_only"),
        task["augmentation_ratio"],
        attacks,
        task["feature_set"],
        name,
        task["hyperparameters_enabled"],
        resolve_persisted_augmentation_ratio=runtime.resolve_persisted_augmentation_ratio,
        send_exception_via_telegram=lambda *args: None,
    )
    return Experiment(
        dict(
            dataset=summary["dataset"],
            run=summary["run"],
            seed=summary.get("seed"),
            execution_mode=mode,
            detail_index=index,
            global_id=task.get("global_id", index + 1),
            identity=json.dumps(key, separators=(",", ":")),
            identity_complete=mode == "separate_files" or bool(attacks),
            original_train_rows=task.get("original_train_count") or task.get("expected_n_samples_train") or None,
            train_rows=task.get("expected_n_samples_train") or None,
            test_rows=task.get("expected_n_samples_test") or None,
            classifier=name,
            feature_set=task["feature_set"],
            augmentation_ratio=task["augmentation_ratio"],
            hyperparameters_enabled=task["hyperparameters_enabled"],
            cache_status=detail["status"],
            scheduled_position=position,
            confidence="unknown",
            solo="unknown",
            solo_reason=(
                detail.get("reason")
                if detail["status"] == "unresolved"
                else "population, features, classes or HPO unverified"
            ),
            overlap="not_selected",
            selected_width=task.get("expected_n_features") or None,
        )
    )


def summarize(entry: dict, experiments: list[Experiment]) -> None:
    """Publish reconciled counts, stable order and the actual maxima across all modeled candidates."""
    rows = [experiment.row for experiment in experiments]
    if len({row["global_id"] for row in rows}) != len(rows) or len({row["identity"] for row in rows}) != len(rows):
        raise ValueError("Duplicate forecast identity in run")
    entry["experiments"] = rows
    counts = Counter(dict.fromkeys(("feasible", "conditional", "constrained", "unknown", "excluded"), 0))
    counts.update(row["solo"] for row in rows)
    counts.update(cached=entry["planned_recovered"], skipped=entry["skipped"])
    if sum(counts.values()) != entry["eligible"] + entry["skipped"]:
        raise ValueError("Unreconciled forecast coverage")
    entry["forecast_counts"] = dict(counts)
    entry["overlap_counts"] = dict(Counter(row["overlap"] for row in rows))
    order = sorted((row for row in rows if row["scheduled_position"]), key=lambda row: row["scheduled_position"])
    entry["first_planned_global_id"] = order[0]["global_id"] if order else None
    entry["first_planned_group"] = (
        [order[0][key] for key in ("feature_set", "hyperparameters_enabled", "augmentation_ratio")] if order else None
    )
    entry["first_solo_candidate_global_id"] = next(
        (row["global_id"] for row in order if row["solo"] in ("feasible", "conditional")), None
    )
    entry["maxima"] = {}
    for key in ("peak_memory_bytes", "peak_disk_bytes", "accelerator_bytes"):
        peak = max(
            (row for row in rows if row.get(key) and row["confidence"] != "unknown"),
            key=lambda row: row[key],
            default=None,
        )
        if peak is not None:
            entry["maxima"][key] = {"global_id": peak["global_id"], "bytes": peak[key]}


def csv_values(row: dict) -> dict:
    """Keep scalar fields directly usable and serialize only nested breakdowns."""
    return {
        f"forecast_{key}": json.dumps(value, separators=(",", ":")) if isinstance(value, dict) else value
        for key in CSV_FIELDS
        if (value := row.get(key)) is not None
    }
