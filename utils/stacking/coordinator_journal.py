"""Best-effort immutable observations of the existing Stacking coordinator states."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from utils.dashboard_metadata import publish_metadata
from utils.stacking.run_metrics import parse_logical_run_filename, statistics_root


class CoordinatorJournal:
    """Observe actual coordinator transitions without modifying its registry or cache.

    A grid has its own event sequence. No state is inferred from an absent event.
    """

    def __init__(self, runtime, payload, tasks, execution_id):
        self.runtime = runtime
        self.payload = payload
        self.tasks = tasks
        self.execution_id = str(execution_id)
        self.grid_id = uuid4().hex
        self.sequence = 0
        self._scope = None

    def record(self, global_id, state, worker_pid=None):
        if state not in {
            "dequeued",
            "training_started",
            "cache_recovered",
            "computed",
            "skipped",
            "failed",
            "child_exit",
            "termination_requested",
        }:
            return False
        try:
            task = self.tasks.get(global_id)
            if task is None:
                return False
            runtime, payload = self.runtime, self.payload
            if self._scope is None:
                config = payload["config"]
                cache = Path(
                    runtime.get_cache_file_path(
                        payload["cache_ref_file"], config=config
                    )
                )
                scope = parse_logical_run_filename(cache.name)
                if scope is None:
                    return False
                directory = (
                    statistics_root(cache.parent, config).parent / "Dashboard_Events"
                )
                if directory.is_symlink():
                    return False
                directory.mkdir(exist_ok=True)
                self._scope = (scope, directory)
            (family, run, _primary), directory = self._scope
            if task["experiment_run"] != run:
                return False
            identity = runtime.build_resume_cache_key(
                payload["execution_mode"],
                task["data_source_label"],
                task["experiment_mode"],
                task["augmentation_ratio"],
                payload["attack_types_combined"],
                task["feature_set"],
                task["classifier_name"],
                task["hyperparameters_enabled"],
            )
            if len(identity) != 8 or not all(
                isinstance(value, str) for value in identity
            ):
                return False
            self.sequence += 1
            event_id = uuid4().hex
            return publish_metadata(
                directory / f"{event_id}.lifecycle_meta.json",
                {
                    "schema_version": 1,
                    "event_kind": "stacking_coordinator_transition",
                    "event_id": event_id,
                    "execution_id": self.execution_id,
                    "grid_id": self.grid_id,
                    "sequence": self.sequence,
                    "recorded_utc": datetime.now(timezone.utc).isoformat(),
                    "cache_family": family,
                    "experiment_run": run,
                    "cache_identity": list(identity),
                    "global_id": global_id,
                    "state": state,
                    "worker_pid": worker_pid,
                },
            )
        except Exception:
            return False

    def record_status(self, status):
        """Map only the producer's explicit queue events, never heartbeat guesses."""
        try:
            kind = status.get("status")
            state = {
                "running": "dequeued",
                "training_start": "training_started",
                "error": "failed",
            }.get(kind)
            if kind == "progress":
                state = {
                    "cached": "cache_recovered",
                    "computed": "computed",
                    "skipped": "skipped",
                }.get(status.get("event"))
            return (
                self.record(status.get("global_id"), state, status.get("pid"))
                if state
                else False
            )
        except Exception:
            return False
