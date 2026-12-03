"""Preserve HPO metric mappings while recording explicit evaluation outcomes."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from utils.dashboard_metadata import publish_metadata


class ObservedMetrics(dict):
    """Dict-compatible metric values with out-of-band evaluation metadata."""

    def __init__(self, metrics, state, valid_folds=None, expected_folds=None):
        super().__init__(metrics)
        self.evaluation_state = state
        self.valid_folds = valid_folds
        self.expected_folds = expected_folds


def publish_trial_observation(cache_path, row, metrics):
    """Best-effort sidecar; never add fields to the existing cache CSV schema."""
    try:
        directory = Path(cache_path).parent / "Dashboard_Trials"
        directory.mkdir(parents=True, exist_ok=True)
        event_id = uuid4().hex
        state = getattr(metrics, "evaluation_state", "failed_without_metrics" if metrics is None else "unknown")
        event = {key: row.get(key) for key in ("trial_hash", "model_name", "feature_set", "dataset_name", "file_name", "params", "timestamp_full", "f1_score", "elapsed_time_s")}
        return publish_metadata(directory / f"{event_id}.trial_meta.json", {"schema_version": 1, "event_id": event_id, "recorded_utc": datetime.now(timezone.utc).isoformat(), "evaluation_state": state, "valid_folds": getattr(metrics, "valid_folds", None), "expected_folds": getattr(metrics, "expected_folds", None), **event})
    except Exception:
        return False
