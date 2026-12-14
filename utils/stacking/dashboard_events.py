"""Persist verified cache outcomes outside the authoritative resume cache."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from utils.dashboard_metadata import publish_metadata
from utils.stacking.run_metrics import parse_logical_run_filename, statistics_root


def publish_cache_event(runtime, reference, config, identity, state):
    """Best-effort observation; the caller's persistence outcome stays authoritative."""
    if (
        state == "persistence_verified"
        and config
        and any(config.get("evaluation", {}).get("experiment_run_workers", {}).values())
    ):
        import json
        from utils.stacking.run_scheduler import report_commit

        report_commit(json.dumps(identity, separators=(",", ":")))
    try:
        run = runtime.get_current_experiment_run(config)
        path = Path(runtime.get_cache_file_path(reference, config=config))
        parsed = parse_logical_run_filename(path.name)
        if (
            parsed is None
            or parsed[1] != run
            or not isinstance(identity, (tuple, list))
            or len(identity) != 8
            or not all(isinstance(value, str) for value in identity)
        ):
            return False
        directory = statistics_root(path.parent, config).parent / "Dashboard_Events"
        if directory.is_symlink():
            return False
        directory.mkdir(exist_ok=True)
        event_id = uuid4().hex
        return publish_metadata(
            directory / f"{event_id}.lifecycle_meta.json",
            {
                "schema_version": 1,
                "event_kind": "stacking_cache_persistence",
                "event_id": event_id,
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
                "cache_family": parsed[0],
                "experiment_run": run,
                "cache_identity": list(identity),
                "state": state,
            },
        )
    except Exception:
        return False
