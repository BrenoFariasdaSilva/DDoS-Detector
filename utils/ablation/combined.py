"""Select combined publication contents without changing scientific calculations."""

from argparse import Namespace
from statistics import mean
from typing import Callable

from utils.stacking.statistics_identity import token

from .effects import Record
from .runner import DatasetReport

Tables = dict[str, list[Record]]


def _coverage(reports: list[DatasetReport], shared: list[Record]) -> list[Record]:
    """Report absence of shared designs explicitly per dataset."""
    counts = {r.dataset: 0 for r in reports}
    for row in shared:
        for site in row["means"]:
            counts[site] += 1
    return [
        dict(dataset=site, shared_designs=n, status="available" if n else "no compatible shared designs")
        for site, n in counts.items()
    ]


def _compact(summary: Tables, reports: list[DatasetReport], options: Namespace) -> Tables:
    """Retain only shared contrasts, eligibility, source-level inference and references."""
    shared = summary["cross_dataset"]
    tables = {name: summary[name] for name in ("Datasets", "Study_Availability")}
    if not options.config["studies"]["cross_dataset"]:
        return tables
    tables["Cross_Dataset_Coverage"] = _coverage(reports, shared)
    tables["Cross_Dataset_Effects"] = shared
    tables["Cross_Dataset_Summary"] = [
        dict(
            design=token(row["design"]),
            factor=row["factor"],
            before=row["before"],
            after=row["after"],
            grade=row["grade"],
            metric=row["metric"],
            dataset_count=len(row["means"]),
            mean_delta=mean(row["means"].values()),
            paired_count=sum(row["sample_counts"].values()),
        )
        for row in shared
    ]
    inference = {}
    for effect in summary["Effects"]:
        result = effect["inference"]
        if "source_count" in result:
            inference[effect["design"]] = {
                key: effect[key] for key in ("design", "factor", "before", "after", "metric", "label", "grade")
            }
            inference[effect["design"]]["inference"] = result
    tables["Cross_Dataset_Inference"] = list(inference.values())
    return tables


def combined_tables(
    reports: list[DatasetReport],
    summary: Tables,
    options: Namespace,
    individual: Callable[[DatasetReport, Namespace], Tables],
) -> Tables:
    """Keep legacy consolidation stable while isolating compact, full and index schemas."""
    mode = options.combined_report_mode
    summary["Study_Availability"] = [
        dict(row, dataset=r.dataset) for r in reports for row in r.coverage["Study_Availability"]
    ]
    if mode == "index":
        return {name: summary[name] for name in ("Datasets", "Study_Availability")}
    if mode == "compact":
        return _compact(summary, reports, options)
    if mode == "full":
        for report in reports:
            for name, rows in individual(report, options).items():
                if name not in ("cross_dataset", "Study_Availability", "Datasets", "Effects"):
                    summary.setdefault(name, []).extend(dict(row, dataset=report.dataset) for row in rows)
        return summary
    for name in ("Source_Files", "Experimental_Dimensions", "Run_Coverage", "Missing_Experiments"):
        if (
            name == "Run_Coverage"
            and not options.coverage
            or name == "Missing_Experiments"
            and not options.missing_experiments
        ):
            continue
        summary[name] = [dict(row, dataset=r.dataset) for r in reports for row in r.coverage[name]]
    return summary
