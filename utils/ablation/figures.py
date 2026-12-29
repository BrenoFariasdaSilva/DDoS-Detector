"""Prepare bounded previews of measured results with traceable source rows."""

from collections.abc import Mapping, Sequence
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from utils.stacking.statistics_analysis import DIRECTIONS
from utils.stacking.statistics_identity import token

from .effects import Record

MAX_LABELS = 12


def label_text(value: Any, size: int = 42) -> str:
    """Keep portable printable labels without requiring a platform font or TeX."""
    text = " ".join(str(value).split()).encode("ascii", "backslashreplace").decode()
    return text if len(text) <= size else text[: size - 6] + ".." + text[-4:]


def measure(metric: str) -> str:
    """Describe recorded units and preferred direction."""
    unit = "seconds" if metric.endswith("_s") else "native score"
    return f"{metric.replace('_', ' ')} ({unit}, {DIRECTIONS.get(metric, 'higher')} is better)"


def _effects(rows: Sequence[Record]) -> Iterator[Record]:
    intervals = set()
    for i, row in enumerate(rows):
        metric = row["metric"]
        label = f"{row['model_name']} / {row['factor']}"
        endpoints = f"{label_text(row['before'], 17)} to {label_text(row['after'], 17)}"
        source = Path(row["dataset"]).name
        local = f"{source} / {label}"
        if row.get("label") is not None:
            local = f"{row['label']} | {local}"
            label = f"{row['label']} | {label}"
        kind = "class" if row.get("label") is not None else "efficiency" if metric.endswith("_s") else "contribution"
        yield dict(
            kind=kind,
            metric=metric,
            label=local,
            endpoints=endpoints,
            y=row["Mean"],
            index=i,
            support=f"{row['grade']}  n={row['Sample Count']}",
        )
        references = tuple(sorted(pair["reference"] for pair in row.get("pairs", [])))
        if references and row["factor"] == "augmentation" and not metric.endswith("_s") and row.get("label") is None:
            yield dict(
                kind="sensitivity",
                metric=metric,
                x=float(row["after"]),
                group=(row["dataset"], row["before"], row["grade"], row["model_name"], references),
                y=row["Mean"],
                index=i,
                support=f"{row['grade']}  n={row['Sample Count']}",
            )
        inference = row["inference"]
        if "interval" in inference and row["design"] not in intervals:
            intervals.add(row["design"])
            yield dict(
                kind="interval",
                metric=metric,
                label=label,
                endpoints=endpoints,
                y=inference["source_mean"],
                index=i,
                interval=inference["interval"],
                support=f"{inference['confidence']:.1%}  n={inference['source_count']}",
            )


def points(tables: Mapping[str, Sequence[Record]]) -> Iterator[Record]:
    """Read only already eligible rows. Never compute uncertainty or pool populations here."""
    for point in _effects(tables.get("Effects", [])):
        yield dict(point, table="Effects")
    for i, row in enumerate(tables.get("Run_Coverage", [])):
        if row["coverage"] is not None:
            yield dict(
                kind="coverage",
                metric="fraction of eligible tasks",
                label=f"{row['family'][:8]} / run {row['run']}",
                y=row["coverage"],
                table="Run_Coverage",
                index=i,
                support=f"{row['completed']}/{row['eligible']}",
            )
    shared_table = "Cross_Dataset_Effects" if "Cross_Dataset_Effects" in tables else "cross_dataset"
    for i, row in enumerate(tables.get(shared_table, [])):
        for dataset, value in row["means"].items():
            yield dict(
                kind="cross_dataset",
                metric=row["metric"],
                label=Path(dataset).name + " / " + token(dataset)[:6],
                y=value,
                index=i,
                table=shared_table,
                group=token(row["design"]),
                support=f"{row['grade']}  n={row['sample_counts'][dataset]}",
            )
    for i, row in enumerate(tables.get("stability", [])):
        yield dict(
            kind="stability",
            metric=row["metric"],
            label=row["observations"][0][:12],
            y=row["standard_deviation"],
            index=i,
            table="stability",
            support=f"n={row['count']}",
        )
    for table, field in (("feature_reduction", "reduction"), ("xai_agreement", "importance"), ("interactions", None)):
        for i, row in enumerate(tables.get(table, [])):
            for metric, delta in row["deltas"].items():
                if metric.endswith("_s"):
                    continue
                if field:
                    yield dict(
                        kind=table, metric=metric, x=row[field], y=delta, index=i, table=table, group=row["grade"]
                    )
                else:
                    yield dict(
                        kind=table,
                        metric=metric,
                        y=delta,
                        label=" x ".join(row["factors"]),
                        support=f"{row['grade']}  run {row['run']}",
                        index=i,
                        table=table,
                    )
    for i, row in enumerate(tables.get("pareto", [])):
        yield dict(
            kind="pareto",
            metric=row["score"],
            x=row["resource"],
            y=row["value"],
            efficient=row["efficient"],
            group=(row["cohort"], row["cost"]),
            index=i,
            table="pareto",
        )
    for table in ("optimization_convergence", "generator_convergence"):
        for i, row in enumerate(tables.get(table, [])):
            values = row["points"] if "points" in row else [(row["step"], row["value"])]
            for step, value in values:
                yield dict(
                    kind=table,
                    metric=row["metric"],
                    x=step,
                    y=value,
                    index=i,
                    table=table,
                    group=(
                        row["dataset"],
                        str(row["series"]),
                        str(Path(row["source"]).parent) if "step" in row else row["source"],
                    ),
                )


def previews(tables: Mapping[str, Sequence[Record]]) -> Iterator[list[Record]]:
    """Yield all points in each selected panel for callers inspecting evidence."""
    for rows, _ in selected_panels(tables):
        yield rows


def selected_panels(
    tables: Mapping[str, Sequence[Record]], *, bounded: bool = False
) -> Iterator[tuple[list[Record], int]]:
    """Select a single comparable panel per study and metric, retaining its population key."""
    panels: dict[tuple, list[Record]] = defaultdict(list)
    counts: dict[tuple, int] = defaultdict(int)
    for point in points(tables):
        key = point["kind"], point["metric"], point.get("group")
        counts[key] += 1
        if not bounded or "x" in point or counts[key] <= MAX_LABELS:
            panels[key].append(point)
    chosen: dict[tuple, tuple[list[Record], int]] = {}
    for (kind, metric, group), rows in panels.items():
        if (kind.endswith("convergence") or kind == "sensitivity") and len({row["x"] for row in rows}) < 2:
            continue
        chosen_key = (kind, metric)
        size = counts[kind, metric, group]
        if chosen_key not in chosen or size > chosen[chosen_key][1]:
            chosen[chosen_key] = rows, size
    for selected in sorted(chosen):
        yield chosen[selected]
