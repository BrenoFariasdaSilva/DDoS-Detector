"""Build traceable, complete report snapshots separately from experiment storage."""

from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import file_digest
from itertools import chain
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from utils.stacking.statistics_identity import token

from .combined import RowView, Tables, annotate, combined_tables
from .cross_dataset import associations, contributions, efficiency, rankings, sensitivity
from .cross_dataset.groups import COVERAGE
from .coverage import DIMENSIONS
from .dependencies import Snapshot
from .effects import Record
from .observations import SCORES
from .publication import LIMITATIONS, encode, publication, write_table
from .resources.monitor import stage as measure_stage, staged as count_staged
from .snapshots import layout
from .runner import DatasetReport
from .statistics import summary_rows
from .partitions import Estimates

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


def _data(report: DatasetReport, options: Namespace) -> Tables:
    """Limit observation exports to relevant fields and preserve original record identities."""
    tables: Tables = dict(report.coverage)
    for table, flag in (
        ("Run_Coverage", "coverage"),
        ("Experiment_Coverage", "coverage"),
        ("Missing_Experiments", "missing_experiments"),
        ("Excluded_Comparisons", "excluded_comparisons"),
    ):
        if not getattr(options, flag):
            tables.pop(table, None)
    if not options.conflicting_observations:
        tables["Observation_Audit"] = RowView(
            lambda: (row for row in report.coverage["Observation_Audit"] if row["status"] != "conflict")
        )
    fields = (*DIMENSIONS, *SCORES, "per_class_f1_scores", "cache_family", "cv_method")
    tables["Observations"] = RowView(
        lambda: (
            dict(
                identity=item.identity,
                derived_metrics=item.row.get("derived_metrics", []),
                origins=[vars(origin) for origin in item.origins],
                **{name: item.row.get(name) for name in fields},
            )
            for item in report.results
        ),
        len(report.results),
    )
    tables.update(report.analysis.tables)
    if not options.publish_individual_subsets:
        tables.pop("cross_dataset", None)
        tables.pop(COVERAGE, None)
        tables["Study_Availability"] = [r for r in tables["Study_Availability"] if r["study"] != "cross_dataset"]
    return tables


def build(reports: list[DatasetReport], shared: list[Record], options: Namespace, *, local: bool = False) -> Tables:
    """Calculate summary statistics across eligible sources once before partitioning exports."""
    observations = {item.identity: item for report in reports for item in report.results}
    edges = (
        edge
        for report in reports
        for rows in report.analysis.tables.values()
        for edge in rows
        if "reference" in edge and "candidate" in edge and "deltas" in edge
    )
    units = options.config["source_units"]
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
    effects = summary_rows(
        chain(edges, supporting),
        observations,
        policy=options.policy,
        source_units=units,
        inference_enabled=not local
        and options.config["studies"]["cross_dataset"]
        and options.inference_enabled
        and options.compatibility["mode"] == "exact",
    )
    datasets = [
        dict(dataset=r.dataset, observations=len(r.results), source_digest=token(r.coverage["Source_Files"]))
        for r in reports
    ]
    return {"Datasets": datasets, "Effects": effects, "cross_dataset": shared}


def _studies(reports: list[DatasetReport], shared: list[Record], options: Namespace) -> dict[str, list[Record]]:
    """Compute shared summaries independently of the destination and publication mode."""
    if len(reports) < 2 or not options.config["studies"]["cross_dataset"]:
        return {}
    config = options.config["cross_dataset"]
    units = options.config["source_units"]
    results = {r.identity: r for report in reports for r in report.results}
    tables = contributions.tables(shared, results, config, units)
    sources = {r.dataset: r.descriptors for r in reports}
    tables.update(efficiency.tables(shared, results, config["studies"], list(sources)))
    if config["studies"]["dataset_associations"] and config["associations"]["enabled"]:
        tables[associations.TABLE] = associations.associations(shared, results, sources, units, options)
    tables.update(sensitivity.tables(shared, results, units, options, [r.dataset for r in reports]))
    if config["studies"]["classifier_rankings"]:
        tables.update(rankings.tables({r.dataset: r.results for r in reports}, options, units))
    return tables


def _eligibility(tables: Mapping[str, Sequence[Record]], sites: list[str]) -> list[Record]:
    """Summarize scientific availability for the current publication scope."""
    output = []
    for name, rows in tables.items():
        if name == "Classifier_Ranking_Coverage":
            study = "CD04 Classifier rankings"
        elif name.startswith("CD") and name[2:4].isdigit():
            study = name.replace("_", " ")
        else:
            continue
        excluded = [
            r.get("reason") or r.get("status") or "no shared design"
            for r in rows
            if r.get("shared") is False
            or r.get("status") not in (None, "estimated", "available", "descriptive", "exploratory")
        ]
        output.append(
            dict(
                study=study,
                datasets=sites,
                supported=len(rows) - len(excluded),
                excluded=len(excluded),
                reasons=sorted(set(excluded)) if rows else ["no matched evidence"],
            )
        )
    return sorted(output, key=lambda row: row["study"])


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
        layout.locator(old)


def _stage(
    stack: ExitStack,
    staged: dict[Path, Path],
    folder: Path,
    tables: Mapping[str, Sequence[Record]],
    options: Namespace,
    refresh: Record,
) -> Record:
    """Prepare immutable exports without replacing a readable version."""
    folder.mkdir(parents=True, exist_ok=True)
    version = uuid4().hex
    stage = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder, prefix=".stage-")))
    files: dict[str, str] = {}
    index = {
        name: write_table(stage, name, rows, options.config["reporting"], digests=files)
        for name, rows in tables.items()
    }
    for latex, enabled in ((False, options.export_markdown), (True, options.export_latex)):
        if enabled:
            publication(stage, tables, latex)
    figures = []
    if options.generate_plots and options.plot_formats:
        from .render import render

        with measure_stage("plots"):
            figures = render(stage, tables, options.plot_formats)
    for path in sorted(stage.iterdir()):
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if files.setdefault(path.name, digest) != digest:
            raise ValueError("Export digest changed during staging")
    if set(files) != {path.name for path in stage.iterdir()}:
        raise ValueError("Missing staged export")
    target, instant = layout.publication(folder, version, datetime.now(UTC))
    manifest = dict(
        schema=SCHEMA,
        published_at=instant,
        snapshot=version,
        tables=index,
        files=files,
        figures=figures,
        limitations=LIMITATIONS,
        datasets=tables["Datasets"],
        settings=options.config,
        refresh=refresh,
    )
    (stage / "manifest.json").write_text(encode(manifest) + "\n", encoding="utf-8")
    count_staged(stage, refresh.get("summary", {}).get("dataset") if refresh.get("summary") else None)
    staged[stage] = target
    return dict(schema=SCHEMA, snapshot=version, digest=token(manifest), locator=dict(version=1, directory=target.name))


def _install(staged: dict[Path, Path]) -> None:
    """Check each destination again under the publication locks before renaming."""
    for stage, final in staged.items():
        if final.exists() or final.is_symlink():
            raise FileExistsError("Publication target already exists")
        stage.rename(final)


def promote(folder: Path, pointer: Record) -> None:
    """Commit one complete publication with an atomic pointer replacement."""
    version = pointer["snapshot"]
    temp = folder / f".{version}.tmp"
    with temp.open("x", encoding="utf-8") as stream:
        stream.write(encode(pointer) + "\n")
    try:
        os.replace(temp, folder / "current.json")
    finally:
        temp.unlink(missing_ok=True)


def destinations(datasets: list[str], options: Namespace) -> list[Path]:
    """Validate disjoint publication roots before locking or writing."""
    shared = len(datasets) > 1 and options.config["studies"]["cross_dataset"]
    combined = shared if options.combined_report == "auto" else options.combined_report
    if combined and options.combined_report_mode != "standard" and not (options.export_csv or options.export_json):
        raise ValueError("Enable CSV or JSON for combined evidence tables")
    if not combined and not options.individual_reports:
        raise ValueError("Enable individual reports or a combined publication")
    if combined and options.combined_report_mode in ("compact", "index") and not options.individual_reports:
        raise ValueError("Reference-based modes require individual reports. Use full for standalone publication.")
    if shared and (not combined or options.combined_report_mode == "index") and not options.publish_individual_subsets:
        raise ValueError("Shared studies require individual subsets or a combined publication")
    roots = [destination(dataset, options) for dataset in datasets] if options.individual_reports else []
    if combined:
        roots.append(destination(None, options))
    if len({path.resolve() for path in roots}) != len(roots):
        raise ValueError("Overlapping dataset and combined report paths. Specify --output-dir.")
    for root in roots:
        _safe_root(root)
    return roots


def publish(
    reports: list[DatasetReport],
    shared: list[Record],
    options: Namespace,
    *,
    refresh: Record | None = None,
    summaries: list[Record] | None = None,
    verify: Callable[[], None] | None = None,
) -> None:
    """Stage all exports and verify inputs before advancing any publication pointer."""
    if not reports or options.mode != "analyze":
        return
    roots = destinations([r.dataset for r in reports], options)
    pending = {}
    staged: dict[Path, Path] = {}
    by_dataset = {s["dataset"]: s for s in summaries or []}
    with measure_stage("statistics"):
        summary = build(reports, shared, options)
        annotate(reports, summary)
        studies = _studies(reports, shared, options)
    with ExitStack() as stack:
        individual = reports if options.individual_reports else []
        for index, report in enumerate(individual):
            root, entry = roots[index], summary["Datasets"][index]
            tables: Tables = dict(_data(report, options))
            tables["Datasets"] = [entry]
            if options.publish_individual_subsets:
                for name, rows in studies.items():
                    tables[name] = [row for row in rows if rankings.includes(name, row, report.dataset)]
                if studies:
                    tables["Scientific_Eligibility"] = _eligibility(tables, [report.dataset])
            if options.publish_individual_subsets or not options.config["studies"]["cross_dataset"]:
                effects = summary["Effects"]
                tables["Effects"] = (
                    Estimates(effects.store, effects.batch, report.dataset)
                    if isinstance(effects, Estimates)
                    else [row for row in effects if row["dataset"] == report.dataset]
                )
            else:
                tables["Effects"] = build([report], [], options, local=True)["Effects"]
            with measure_stage("export", report.dataset):
                entry["publication"] = pending[root] = _stage(
                    stack, staged, root, tables, options, dict(refresh or {}, summary=by_dataset.get(report.dataset))
                )
        if len(roots) > len(individual):
            with measure_stage("export"):
                summary = combined_tables(reports, summary, options, _data)
                if options.combined_report_mode != "index":
                    summary.update(studies)
                    if studies:
                        summary["Scientific_Eligibility"] = _eligibility(summary, [r.dataset for r in reports])
                joint_refresh = refresh or {}
                if not individual:
                    joint_refresh = dict(joint_refresh, summaries=summaries or [])
                pending[roots[-1]] = _stage(stack, staged, roots[-1], summary, options, joint_refresh)
        if verify:
            verify()
        _install(staged)
    for root, pointer in pending.items():
        promote(root, pointer)


def transform(
    roots: list[Path], prior: list[Snapshot], options: Namespace, refresh: Record, verify: Callable[[], None]
) -> None:
    """Restage verified scientific tables in new formats and relink every combined reference."""
    staged: dict[Path, Path] = {}
    pending: dict[Path, Record] = {}
    references: dict[str, Record] = {}
    with ExitStack() as stack:
        for root, snapshot in zip(roots, prior, strict=True):
            tables: Tables = {name: snapshot.table(name) for name in snapshot.manifest["tables"]}
            for item in tables["Datasets"]:
                if "publication" in item:
                    item["publication"] = references[item["dataset"]]
            metadata = {
                field: snapshot.refresh[field] for field in ("summary", "summaries") if field in snapshot.refresh
            }
            with measure_stage("export"):
                pointer = _stage(stack, staged, root, tables, options, dict(refresh, **metadata))
            if "summary" in metadata:
                references[metadata["summary"]["dataset"]] = pointer
            pending[root] = pointer
            del tables
        verify()
        _install(staged)
    for root, pointer in pending.items():
        promote(root, pointer)
