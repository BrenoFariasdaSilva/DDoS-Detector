"""Serialize bounded resource measurements without disclosing local dataset paths."""

from collections import defaultdict
from pathlib import Path
import platform
from typing import Any

from utils.stacking.statistics_identity import token

from ..publication import encode, write_table

Record = dict[str, Any]
CSV = {"export_csv": True, "export_json": False}


def summary(report: Record, settings: Record, execution: str) -> Record:
    """Flatten execution totals for history without copying per-dataset evidence."""
    result = dict(execution_id=execution, **report["summary"])
    result.update({k: v for k, v in report.get("disk", {}).items() if not isinstance(v, dict)})
    if settings["include_hardware_details"] and settings["include_system_context"]:
        result["architecture"] = platform.machine()
    return result


def _plot(folder: Path, report: Record) -> None:
    """Plot stage times and available process samples on separately labeled axes."""
    from matplotlib.figure import Figure

    from ..render import NAVY, TEAL

    stages: dict[str, float] = defaultdict(float)
    for row in report["stages"]:
        if "wall_s" in row:
            stages[row["stage"]] += row["wall_s"]
    samples = report["samples"]
    panels = [
        (k, label)
        for k, label in (("rss_mib", "Process RSS (MiB)"), ("process_cpu_percent", "Process CPU (%)"))
        if any(row.get(k) is not None for row in samples)
    ]
    count = len(panels) + bool(stages)
    if not count:
        return
    chart = Figure(figsize=(10, 3 * count + 2), layout="constrained")
    axes = iter(chart.subplots(count, 1, squeeze=False)[:, 0])
    if stages:
        ax = next(axes)
        ordered = sorted(stages, key=stages.__getitem__)
        ax.barh([name.replace("_", " ") for name in ordered], [stages[name] for name in ordered], color=TEAL)
        ax.set_xlabel("Inclusive stage time (s), overlapping scopes")
    for key, label in panels:
        ax = next(axes)
        ax.plot(
            [r.get("elapsed_s", i) for i, r in enumerate(samples)],
            [r.get(key) for r in samples],
            color=NAVY,
            marker="o" if len(samples) < 5 else None,
            markersize=4,
        )
        ax.set_xlabel("Elapsed time (s)" if "elapsed_s" in samples[0] else "Sample index")
        ax.set_ylabel(label)
    target = folder / "plots"
    target.mkdir()
    chart.savefig(target / "Resource_Usage.png", dpi=180)


def export(folder: Path, report: Record, settings: Record, row: Record) -> None:
    """Keep shared stages outside dataset totals and label attributable work explicitly."""
    if settings["export_summary"]:
        (folder / "Resource_Summary.json").write_text(encode(row) + "\n", encoding="utf-8")
        write_table(folder, "Resource_Summary", [row], CSV)
        stages, datasets = [], []
        for entry in report["stages"]:
            site = entry["dataset"]
            item = dict(entry, dataset=token(site) if site else None)
            if site:
                datasets.append(item)
            if settings["per_stage"]:
                stages.append(item)
        if stages:
            write_table(folder, "Resource_By_Stage", stages, CSV)
        if datasets:
            write_table(folder, "Resource_By_Dataset", datasets, CSV)
        if disk := report.get("disk"):
            storage = dict(disk)
            if sizes := storage.get("dataset_output_bytes"):
                storage["dataset_output_bytes"] = {token(site): size for site, size in sizes.items()}
            write_table(folder, "Storage_Summary", [storage], CSV)
    if settings["export_samples"]:
        write_table(folder, "Resource_Samples", report["samples"], CSV)
    if settings["generate_plots"]:
        _plot(folder, report)
