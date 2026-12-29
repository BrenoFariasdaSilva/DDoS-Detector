"""Best-effort bounded synthetic source observations; never alter training inputs."""

import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from utils.conversion_integrity import bounded_snapshot
from utils.dashboard_metadata import publish_metadata
from utils.stacking.run_metrics import parse_logical_run_filename, statistics_root


def single_source_snapshot(paths):
    """Only a single, regular, size-bounded source is supported in this contract."""
    try:
        if len(paths) != 1:
            return None
        state, size, data = bounded_snapshot(paths[0])
        if state != "snapshot" or data is None:
            return None
        return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": size}
    except Exception:
        return None


def stable_source_observation(before, paths):
    """Compare pre/post snapshots; this does not prove the exact loader read bytes."""
    if before is not None and before == single_source_snapshot(paths):
        return before
    return None


def publish_quality(output, quality):
    """Record accepted quality evidence beside the successfully written CSV."""
    try:
        from utils import provenance

        if provenance.enabled():
            # The generator has published both the CSV and its mandatory digest companion.
            import json

            companion = Path(output).with_suffix(".provenance.json")
            provenance.record_output(companion)
            provenance.record_generation(json.loads(companion.read_text(encoding="utf-8")))
        if not isinstance(quality, dict) or quality.get("accepted") is not True:
            return False
        snapshot = single_source_snapshot([output])
        if snapshot is None:
            return False
        rows = []
        for item in quality.get("classes", []):
            if not isinstance(item, dict) or not isinstance(item.get("class"), str):
                return False
            row = {"class": item["class"]}
            for key in (
                "mean_shift_standardized",
                "joint_correlation_absolute_difference_mean",
                "low_variance_feature_fraction",
                "reference_near_match_fraction",
            ):
                value = item.get(key)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    and value >= 0
                ):
                    row[key] = value
            rows.append(row)
        if not rows or len({row["class"] for row in rows}) != len(rows):
            return False
        event = uuid4().hex
        path = Path(output)
        return publish_metadata(
            path.with_name(f"{path.name}.{event}.synthetic_quality_meta.json"),
            {
                "schema_version": 1,
                "event_kind": "synthetic_quality_output_snapshot",
                "event_id": event,
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
                "source": snapshot,
                "classes": rows,
            },
        )
    except Exception:
        return False


def publish_utility(runtime, payload, task, ratio_data, training_data, result):
    """Observe fresh augmented evaluations only after successful cache persistence."""
    try:
        snapshot = ratio_data.get("dashboard_source_observation")
        if not isinstance(snapshot, dict):
            return False
        score = result["weighted_f1_score"]
        if type(score) is bool or not math.isfinite(float(score)) or not 0 <= float(score) <= 1:
            return False
        path = Path(runtime.get_cache_file_path(payload["cache_ref_file"], config=payload["config"]))
        parsed = parse_logical_run_filename(path.name)
        if parsed is None or parsed[1] != task["experiment_run"]:
            return False
        directory = statistics_root(path.parent, payload["config"]).parent / "Dashboard_Events"
        if directory.is_symlink():
            return False
        directory.mkdir(exist_ok=True)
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
        if len(identity) != 8 or not all(isinstance(value, str) for value in identity):
            return False
        event = uuid4().hex
        return publish_metadata(
            directory / f"{event}.synthetic_utility_meta.json",
            {
                "schema_version": 1,
                "event_kind": "synthetic_utility_source_observation",
                "event_id": event,
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
                "source": snapshot,
                "cache_family": parsed[0],
                "cache_identity": list(identity),
                "experiment_run": parsed[1],
                "dataset": str(result.get("dataset", "")),
                "model_name": task["classifier_name"],
                "feature_set": task["feature_set"],
                "augmentation_ratio": float(task["augmentation_ratio"]),
                "synthetic_rows": int(training_data["synthetic_rows"]),
                "n_samples_train": int(result["n_samples_train"]),
                "n_samples_test": int(result["n_samples_test"]),
                "weighted_f1_score": float(score),
                "original_split_identity": payload.get("original_split_identity"),
            },
        )
    except Exception:
        return False
