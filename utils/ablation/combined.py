"""Select combined publication contents without changing scientific calculations."""

from argparse import Namespace
from collections.abc import Iterable, Iterator, Sequence
from statistics import mean
from typing import Callable, overload

from utils.stacking.statistics_identity import token

from .cross_dataset.groups import COVERAGE
from .effects import Record
from .runner import DatasetReport

Tables = dict[str, Sequence[Record]]


class RowView(Sequence[Record]):
    """Replay an export projection without holding a second collection of dictionaries."""

    def __init__(self, rows: Callable[[], Iterator[Record]], length: int | None = None):
        self.rows = rows
        self.length = length

    def __len__(self) -> int:
        if self.length is None:
            self.length = sum(1 for _ in self.rows())
        return self.length

    def __iter__(self) -> Iterator[Record]:
        return self.rows()

    @overload
    def __getitem__(self, index: int) -> Record: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[Record]: ...

    def __getitem__(self, index: int | slice) -> Record | Sequence[Record]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        for position, row in enumerate(self):
            if position == index:
                return row
        raise IndexError(index)


def _tagged(parts: Iterable[tuple[str | None, Sequence[Record]]]) -> RowView:
    """Freeze only references to site tables before advancing the outer loop."""
    sources = tuple(parts)
    return RowView(
        lambda: (dict(row, dataset=site) if site is not None else row for site, rows in sources for row in rows),
        sum(len(rows) for _, rows in sources),
    )


def _coverage(reports: list[DatasetReport], shared: Sequence[Record]) -> list[Record]:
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
    if COVERAGE in summary:
        tables[COVERAGE] = summary[COVERAGE]
    tables["Cross_Dataset_Coverage"] = _coverage(reports, shared)
    tables["Cross_Dataset_Effects"] = shared
    tables["Cross_Dataset_Summary"] = [
        dict(
            design=token(row["design"]),
            factor=row["factor"],
            before=row["before"],
            after=row["after"],
            grade=row["grade"],
            compatibility=row["compatibility"],
            metric=row["metric"],
            dataset_count=len(row["means"]),
            mean_delta=mean(row["means"].values()),
            paired_count=sum(row["sample_counts"].values()),
        )
        for row in shared
    ]
    tables["Cross_Dataset_Inference"] = _inference(summary["Effects"], shared)
    return tables


def _inference(effects: Sequence[Record], shared: Sequence[Record]) -> list[Record]:
    """Link strict inference strata to contributing observations and compatible shared contrasts."""
    links = _links(shared)
    strata: dict[str, Record] = {}
    for effect in effects:
        if "source_count" not in effect["inference"]:
            continue
        key = effect["design"]
        if key not in strata:
            fields = ("model_name", "factor", "before", "after", "metric", "label", "grade", "inference")
            strata[key] = dict(inference_design=key, support=[], **{field: effect[field] for field in fields})
        support = {field: effect[field] for field in ("dataset", "source_unit", "pairs")}
        support["shared_designs"] = sorted(
            {
                links[index]
                for pair in effect["pairs"]
                if effect["label"] is None
                and (index := (pair["reference"], pair["candidate"], effect["factor"], effect["metric"])) in links
            }
        )
        strata[key]["support"].append(support)
    return list(strata.values())


def combined_tables(
    reports: list[DatasetReport],
    summary: Tables,
    options: Namespace,
    individual: Callable[[DatasetReport, Namespace], Tables],
) -> Tables:
    """Keep legacy consolidation stable while isolating compact, full and index schemas."""
    mode = options.combined_report_mode
    summary["Study_Availability"] = _tagged((r.dataset, r.coverage["Study_Availability"]) for r in reports)
    if mode == "index":
        return {name: summary[name] for name in ("Datasets", "Study_Availability")}
    if any(COVERAGE in r.coverage for r in reports):
        summary[COVERAGE] = _tagged((None, r.coverage.get(COVERAGE, [])) for r in reports)
    if mode == "compact":
        return _compact(summary, reports, options)
    if mode == "full":
        extra: dict[str, list[tuple[str | None, Sequence[Record]]]] = {}
        for report in reports:
            for name, rows in individual(report, options).items():
                if name not in ("cross_dataset", "Study_Availability", "Datasets", "Effects", COVERAGE):
                    extra.setdefault(name, []).append((report.dataset, rows))
        summary.update({name: _tagged(parts) for name, parts in extra.items()})
        return summary
    for name in ("Source_Files", "Experimental_Dimensions", "Run_Coverage", "Metric_Audit", "Missing_Experiments"):
        if (
            name == "Run_Coverage"
            and not options.coverage
            or name == "Missing_Experiments"
            and not options.missing_experiments
        ):
            continue
        if name == "Metric_Audit" and not any(name in report.coverage for report in reports):
            continue
        summary[name] = _tagged((r.dataset, r.coverage.get(name, [])) for r in reports)
    return summary


def _links(shared: Sequence[Record]) -> dict[tuple, str]:
    """Resolve a metric-specific observation pair to its shared design."""
    links = {}
    for contrast in shared:
        design = token(contrast["design"])
        for pairs in contrast["pairs"].values():
            for pair in pairs:
                links[pair["reference"], pair["candidate"], contrast["factor"], contrast["metric"]] = design
    return links


def annotate(reports: list[DatasetReport], summary: Tables) -> None:
    """Record observed inference decisions for each exact validation comparison."""
    links = _links(summary["cross_dataset"])
    if not links:
        return
    decisions: dict[tuple, set[str]] = {}
    for effect in summary["Effects"]:
        if effect["label"] is not None:
            continue
        for pair in effect["pairs"]:
            design = links.get((pair["reference"], pair["candidate"], effect["factor"], effect["metric"]))
            if design:
                decisions.setdefault((effect["dataset"], design), set()).add(effect["inference"]["status"])
    for report in reports:
        for row in report.coverage.get(COVERAGE, []):
            if row["inference"] == "see metric_inference":
                row["metric_inference"] = {
                    metric: sorted(decisions.get((report.dataset, design), {"no eligible effect"}))
                    for metric, design in row["metric_designs"].items()
                }
