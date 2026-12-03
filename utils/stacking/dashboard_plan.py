"""Publish actual eligible Stacking plans without changing scheduling decisions."""

from datetime import datetime, timezone
from pathlib import Path

from utils.dashboard_metadata import publish_metadata
from utils.stacking.run_metrics import parse_logical_run_filename, statistics_root


def plan_records(eligible, skipped, family, run, mode, attacks, identity_builder):
    """Use the production cache key builder for both eligible and skipped combinations."""
    records = []
    for combinations, skip in ((eligible, False), (skipped, True)):
        for feature, optimized, ratio, classifier in combinations:
            experiment = (
                "original_only"
                if ratio is None
                else "original_training_augmented_training"
            )
            source = (
                "Original"
                if ratio is None
                else f"TrainingAugmented@{int(float(ratio) * 100)}%"
            )
            if mode == "combined_files":
                source += " Combined Files" if ratio is None else "_CombinedFiles"
            identity = identity_builder(
                mode, source, experiment, ratio, attacks, feature, classifier, optimized
            )
            records.append(
                {
                    "cache_family": family,
                    "cache_identity": list(identity),
                    "experiment_run": run,
                    "skip": skip,
                }
            )
    return records


def publish_runtime_plan(runtime, file, config, eligible, skip_summary, mode, attacks):
    """Best-effort sidecar for a started nonempty plan; never authorize execution."""
    if not eligible:
        return False
    try:
        run = runtime.get_current_experiment_run(config)
        cache = Path(
            runtime.get_cache_file_path(file, config=config, experiment_run=run)
        )
        parsed = parse_logical_run_filename(cache.name)
        if parsed is None or parsed[1] != run:
            return False
        family = parsed[0]
        skipped = [
            record["combination"]
            for record in skip_summary.get("skipped_combinations", [])
        ]
        records = plan_records(
            eligible,
            skipped,
            family,
            run,
            mode,
            attacks,
            runtime.build_resume_cache_key,
        )
        if len(records) > 50000:
            return False
        folder = statistics_root(cache.parent, config).parent / "Dashboard_Plans"
        if folder.is_symlink():
            return False
        folder.mkdir(exist_ok=True)
        return publish_metadata(
            folder / (cache.stem + ".plan_meta.json"),
            {
                "schema_version": 1,
                "plan_kind": "runtime_stacking_plan",
                "cache_family": family,
                "experiment_run": run,
                "execution_mode": mode,
                "dataset_reference": str(file),
                "published_utc": datetime.now(timezone.utc).isoformat(),
                "records": records,
            },
        )
    except (OSError, AttributeError, TypeError, ValueError, KeyError, OverflowError):
        return False
