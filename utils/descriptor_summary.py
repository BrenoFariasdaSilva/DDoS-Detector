"""Atomic, run-scoped inventory of descriptor decisions, including cache hits."""

import csv
import json
from contextlib import contextmanager
from pathlib import Path

from utils.atomic_file import atomic_write
from utils.oom_artifact import output_lock


class SamplingSummary:
    """Only consume metadata for inputs reported by this run. Avoid historical glob results."""

    fields = (
        "dataset",
        "input",
        "mode",
        "status",
        "population",
        "selected",
        "minimum_sample_bound",
        "effective_limit",
        "quota_infeasible",
        "reason",
        "limiting_features",
        "class_checks",
        "quota_bounds",
        "excluded_empty_predictors",
        "excluded_empty_inputs",
        "metadata",
        "outcome",
        "algorithm",
        "allocation",
        "best_size",
        "worst_class_agreement",
        "positions_sha256",
        "seed",
        "tsne_max_samples",
        "tsne_variability_percent",
        "implementation_sha256",
    )

    def __init__(self, destination):
        self.path = Path(destination)
        self.rows: dict[tuple[str, str], dict] = {}

    @contextmanager
    def track_failure(self, dataset, source, mode="file"):
        """Track the active projection and publish only decisions verified in this run."""
        active = source, mode

        def decision(current, view="file", *, metadata=None, reused=False):
            nonlocal active
            active = current, view
            if metadata is not None:
                self.add(dataset, metadata, reused=reused)
                active = source, mode
                self.publish()

        try:
            yield decision
        except Exception as error:
            if not isinstance(error, MemoryError):
                current, view = active
                self.rows[dataset, f"{view}:{current}"] = dict(
                    dataset=dataset,
                    input=current,
                    mode=view,
                    status="failed",
                    outcome="failed",
                    reason=type(error).__name__,
                )
                try:
                    self.publish()
                except Exception as publication:
                    error.add_note(f"Cannot publish failure summary: {type(publication).__name__}")
            raise

    def unavailable(self, dataset, source, reason, mode="file"):
        self.rows[dataset, f"{mode}:{source}"] = dict(
            dataset=dataset, input=source, mode=mode, status="unavailable", outcome="unavailable", reason=reason
        )

    def files(self, dataset, files, config, *, reused=()):
        directory = config.get("paths", {}).get("data_separability_subdir", "Data_Separability")
        for source in map(Path, files):
            self.add(
                dataset,
                source.parent / directory / f"TSNE_sampling_{source.stem}.json",
                reused=source.resolve() in reused,
            )

    def add(self, dataset, path, *, reused=False):
        path = Path(path)
        try:
            record = json.loads(path.read_bytes())
            if not isinstance(record, dict) or record.get("status") not in ("completed", "skipped", "failed"):
                raise ValueError("No terminal decision")
        except (ValueError, OSError) as error:
            self.unavailable(dataset, path, str(error))
            return
        best = record.get("best_candidate") or (record.get("attempts") or [{}])[-1]
        checks = best.get("classes", [])
        measured = (
            bool(checks) and not best.get("quota_only") and all(c.get("relative_error") is not None for c in checks)
        )
        outcome = record.get("outcome", record["status"])
        if record["status"] == "completed":
            outcome = "reused" if reused else "generated"
        features = sorted({c["limiting_feature"] for c in checks if c.get("limiting_feature") and not c.get("passed")})
        row = {field: record.get(field, "") for field in self.fields}
        row.update(
            dataset=dataset,
            input=record.get("source", path.stem),
            mode=record.get("mode", "file"),
            metadata=str(path),
            outcome=outcome,
            allocation=best.get("allocation", record.get("allocation", "")),
            best_size=best.get("size", "") if not best.get("quota_only") else "",
            worst_class_agreement=1 - max(c["relative_error"] for c in checks) if measured else "",
            limiting_features=features,
            class_checks=checks,
        )
        self.rows[dataset, str(path.resolve())] = {
            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()
        }

    def publish(self):
        def write(staged):
            with open(staged, "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.fields)
                writer.writeheader()
                for key in sorted(self.rows):
                    writer.writerow(self.rows[key])

        with output_lock(self.path):
            atomic_write(self.path, write)
        print(f"[DESCRIPTOR] Sampling summary: {self.path} ({len(self.rows)} records)", flush=True)
