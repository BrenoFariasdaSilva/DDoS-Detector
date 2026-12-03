"""Preserve HPO metric mappings while recording explicit evaluation outcomes."""

from datetime import datetime, timezone
import math
from pathlib import Path
from uuid import uuid4

from utils.dashboard_metadata import publish_metadata


UNOBSERVED = object()


class ObservedMetrics(dict):
    """Dict-compatible metric values with out-of-band evaluation metadata."""

    def __init__(self, metrics, state, valid_folds=None, expected_folds=None):
        super().__init__(metrics)
        self.evaluation_state = state
        self.valid_folds = valid_folds
        self.expected_folds = expected_folds


def evaluated_metrics(metrics, valid_folds, expected_folds):
    """Capture missing objectives before the historical fallback is applied."""
    value = metrics.get("f1_score")
    try:
        valid = not isinstance(value, bool) and math.isfinite(float(value)) and 0 <= float(value) <= 1
    except (ValueError, TypeError):
        valid = False
    state = "objective_unavailable" if not valid else "completed" if valid_folds == expected_folds else "partial_folds"
    return ObservedMetrics(metrics, state, valid_folds, expected_folds)


def publish_trial_observation(cache_path, row, metrics):
    """Best-effort sidecar; never add fields to the existing cache CSV schema."""
    if metrics is UNOBSERVED:
        return False
    try:
        directory = Path(cache_path).parent / "Dashboard_Trials"
        directory.mkdir(parents=True, exist_ok=True)
        event_id = uuid4().hex
        state = getattr(metrics, "evaluation_state", "failed_without_metrics" if metrics is None else "unknown")
        event = {key: row.get(key) for key in ("trial_hash", "model_name", "feature_set", "dataset_name", "file_name", "params", "timestamp_full", "f1_score", "elapsed_time_s")}
        return publish_metadata(directory / f"{event_id}.trial_meta.json", {"schema_version": 1, "event_id": event_id, "recorded_utc": datetime.now(timezone.utc).isoformat(), "evaluation_state": state, "valid_folds": getattr(metrics, "valid_folds", None), "expected_folds": getattr(metrics, "expected_folds", None), **event})
    except Exception:
        return False
