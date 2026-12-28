"""Build traceable, complete report snapshots separately from experiment storage."""

from argparse import Namespace
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from utils.stacking.statistics_identity import token

from .coverage import DIMENSIONS
from .effects import Record
from .observations import SCORES
from .publication import LIMITATIONS, encode, publication, write_table
from .runner import DatasetReport
from .statistics import summarize

SCHEMA = "ablation-v1"


def destination(dataset: str | None, options: Namespace) -> Path:
    """Separate archive, directory and combined outputs without trusting archive names."""
    custom = options.directory != "ablation"
    root = Path(options.directory) if custom else options.dataset_root
    if dataset is None:
        return root / "ablation"
    if custom or "!/" in dataset:
        return root / "ablation" / "datasets" / token(dataset)
    return Path(dataset) / "ablation"


def _data(report: DatasetReport, options: Namespace) -> dict[str, list[Record]]:
    """Limit observation exports to relevant fields and preserve original record identities."""
    tables = dict(report.coverage)
    for table, flag in (
        ("Run_Coverage", "coverage"),
        ("Experiment_Coverage", "coverage"),
        ("Missing_Experiments", "missing_experiments"),
        ("Excluded_Comparisons", "excluded_comparisons"),
    ):
        if not getattr(options, flag):
            tables.pop(table, None)
    if not options.conflicting_observations:
        tables["Observation_Audit"] = [row for row in tables["Observation_Audit"] if row["status"] != "conflict"]
    fields = (*DIMENSIONS, *SCORES, "per_class_f1_scores", "cache_family", "cv_method")
    tables["Observations"] = [
        dict(
            identity=item.identity,
            origins=[vars(origin) for origin in item.origins],
            **{name: item.row.get(name) for name in fields},
        )
        for item in report.results
    ]
    tables.update(report.analysis.tables)
    return tables


def build(reports: list[DatasetReport], shared: list[Record], options: Namespace) -> dict[str, list[Record]]:
    """Calculate summary statistics across eligible sources once before partitioning exports."""
    observations = {item.identity: item for report in reports for item in report.results}
    edges = (
        edge
        for report in reports
        for rows in report.analysis.tables.values()
        for edge in rows
        if "reference" in edge and "candidate" in edge and "deltas" in edge
    )
    units = {
        str(Path(key).resolve()) if "!/" not in key else key: value
        for key, value in options.config["source_units"].items()
    }
    supporting = (
        dict(
            dataset=dataset,
            factor=study["factor"],
            before=study["before"],
            after=study["after"],
            grade=study["grade"],
            deltas={study["metric"]: pair["delta"]},
            **pair,
        )
        for study in shared
        for dataset, pairs in study["pairs"].items()
        for pair in pairs
    )
    effects = summarize(chain(edges, supporting), observations, policy=options.policy, source_units=units)
    datasets = [
        dict(dataset=r.dataset, observations=len(r.results), source_digest=token(r.coverage["Source_Files"]))
        for r in reports
    ]
    return {"Datasets": datasets, "Effects": effects, "cross_dataset": shared}


def _safe_root(folder: Path) -> None:
    """Refuse redirects or unrelated publication pointers before creating files."""
    if ".." in folder.parts:
        raise ValueError("Output paths must not contain parent traversal")
    for path in (
        *reversed(folder.absolute().parents),
        folder.absolute(),
        folder / "snapshots",
        folder / "current.json",
    ):
        if path.is_symlink():
            raise ValueError("Unsafe output symlink")
    pointer = folder / "current.json"
    if pointer.exists():
        if not pointer.is_file() or pointer.stat().st_size > 4096:
            raise ValueError("Invalid publication pointer")
        old = json.loads(pointer.read_text(encoding="utf-8"))
        if not isinstance(old, dict) or old.get("schema") != SCHEMA:
            raise ValueError("Unrecognized publication pointer")


def _publish(folder: Path, tables: dict[str, list[Record]], options: Namespace) -> Record:
    """Expose immutable files through one atomic pointer, leaving previous versions readable."""
    snapshots = folder / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    version = uuid4().hex
    with tempfile.TemporaryDirectory(dir=snapshots) as temporary:
        stage = Path(temporary)
        index = {name: write_table(stage, name, rows, options.config["reporting"]) for name, rows in tables.items()}
        for latex, enabled in ((False, options.export_markdown), (True, options.export_latex)):
            if enabled:
                publication(stage, tables, latex)
        figures = []
        if options.generate_plots and options.plot_formats:
            from .render import render

            figures = render(stage, tables, options.plot_formats)
        files = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(stage.iterdir())}
        manifest = dict(
            schema=SCHEMA,
            snapshot=version,
            tables=index,
            files=files,
            figures=figures,
            limitations=LIMITATIONS,
            datasets=tables["Datasets"],
            settings=options.config,
        )
        (stage / "manifest.json").write_text(encode(manifest) + "\n", encoding="utf-8")
        stage.rename(snapshots / version)
    pointer = dict(schema=SCHEMA, snapshot=version, digest=token(manifest))
    temp = folder / f".{version}.tmp"
    with temp.open("x", encoding="utf-8") as stream:
        stream.write(encode(pointer) + "\n")
    try:
        os.replace(temp, folder / "current.json")
    finally:
        temp.unlink(missing_ok=True)
    return pointer


def publish(reports: list[DatasetReport], shared: list[Record], options: Namespace) -> None:
    """Publish selected per-source results, then an optional joint inventory and analysis."""
    if not reports or options.mode != "analyze":
        return
    combined = len(reports) > 1 and options.config["studies"]["cross_dataset"]
    roots = [destination(r.dataset, options) for r in reports]
    if combined:
        roots.append(destination(None, options))
    if len({path.resolve() for path in roots}) != len(roots):
        raise ValueError("Overlapping dataset and combined report paths. Specify --output-dir.")
    for root in roots:
        _safe_root(root)
    summary = build(reports, shared, options)
    for report, root, entry in zip(reports, roots[: len(reports)], summary["Datasets"], strict=True):
        tables = _data(report, options)
        for name in ("Datasets", "Effects"):
            tables[name] = [row for row in summary[name] if row["dataset"] == report.dataset]
        entry["publication"] = _publish(root, tables, options)
    if combined:
        for name in (
            "Source_Files",
            "Study_Availability",
            "Experimental_Dimensions",
            "Run_Coverage",
            "Missing_Experiments",
        ):
            if (
                name == "Run_Coverage"
                and not options.coverage
                or name == "Missing_Experiments"
                and not options.missing_experiments
            ):
                continue
            summary[name] = [dict(row, dataset=r.dataset) for r in reports for row in r.coverage[name]]
        _publish(roots[-1], summary, options)
