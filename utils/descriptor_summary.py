"""Atomic, run-scoped inventory of descriptor decisions, including cache hits."""

import csv
import json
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
    )

    def __init__(self, destination):
        self.path = Path(destination)
        self.rows: dict[tuple[str, str], dict] = {}

    def unavailable(self, dataset, source, reason):
        self.rows[dataset, str(source)] = dict(dataset=dataset, input=source, status="unavailable", reason=reason)

    def files(self, dataset, files, config):
        directory = config.get("paths", {}).get("data_separability_subdir", "Data_Separability")
        for source in map(Path, files):
            self.add(dataset, source.parent / directory / f"TSNE_sampling_{source.stem}.json")

    def add(self, dataset, path):
        path = Path(path)
        try:
            record = json.loads(path.read_bytes())
            if not isinstance(record, dict) or record.get("status") not in ("completed", "skipped", "failed"):
                raise ValueError("No terminal decision")
        except (ValueError, OSError) as error:
            self.unavailable(dataset, path, str(error))
            return
        last = (record.get("attempts") or [{}])[-1]
        checks = last.get("classes", [])
        features = sorted({c["limiting_feature"] for c in checks if c.get("limiting_feature") and not c.get("passed")})
        row = {field: record.get(field, "") for field in self.fields}
        row.update(
            dataset=dataset,
            input=record.get("source", path.stem),
            mode=record.get("mode", "file"),
            metadata=str(path),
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
