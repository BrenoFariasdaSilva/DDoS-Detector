"""Bounded scientific panels with explicit support and table references."""

from collections.abc import Mapping, Sequence
from collections import defaultdict
from collections.abc import Iterator
from math import sqrt, ulp
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import norm, studentized_range

from utils.stacking.statistics_identity import token

from ..effects import Record
from ..figures import label_text, measure
from .associations import TABLE
from .contributions import TABLES
from .efficiency import FRONT
from .sensitivity import NAMES

TEAL = "#00766C"
INK = "#19334A"
RUST = "#AC4622"
PANELS = {
    "changes": (TABLES[0], "Component improvement"),
    "directions": (TABLES[0], "Direction outside the neutral band"),
    "forest": (NAMES["meta_analysis"], "Source estimates and pooled change"),
    "correlations": ("Classifier_Rank_Correlations", "Classifier rank agreement"),
    "critical": ("Classifier_Ranking_Consistency", "Critical difference in average ranks"),
    "doses": (TABLES[6], "Observed augmentation response"),
    "interaction": ("interactions", "Controlled interaction contrasts"),
    "heterogeneity": (NAMES["heterogeneity"], "Between-source variance"),
    "influence": (NAMES["sensitivity_analysis"], "Change after omitting one dataset"),
    "association": (TABLE, "Dataset characteristics and improvement"),
    "frontier": (FRONT, "Predictive score and historical cost"),
    "eligibility": ("Scientific_Eligibility", "Scientific evidence by study"),
}


def _panels(tables: Mapping[str, Sequence[Record]]) -> Iterator[tuple[str, list[tuple[int, Record]]]]:
    """Select one homogeneous preview per kind without aggregating omitted designs."""
    for kind, (name, _) in PANELS.items():
        if kind == "interaction" and "Scientific_Eligibility" not in tables:
            continue
        groups: dict[tuple, list[tuple[int, Record]]] = defaultdict(list)
        for i, row in enumerate(tables.get(name, [])):
            if kind == "eligibility":
                groups[()].append((i, row))
                continue
            if kind == "interaction":
                if not row.get("dataset") or not row.get("levels") or not row.get("corners"):
                    continue
                for metric, value in row["deltas"].items():
                    if not metric.endswith("_s"):
                        key = (metric, row["grade"], row["dataset"], token([row["factors"], row["levels"]]))
                        groups[key].append((i, dict(row, metric=metric, value=value)))
                continue
            if "metric" not in row or "grade" not in row:
                continue
            if kind in ("forest", "heterogeneity") and row.get("status") != "estimated":
                continue
            if kind == "influence" and (row.get("exclusion") != "dataset" or row["change"] is None):
                continue
            if kind == "association" and len(row.get("points", [])) < 2:
                continue
            if kind == "critical" and (
                row.get("friedman_holm", 1) >= 0.05 or row.get("has_ties", True) or len(row["methods"]) > 12
            ):
                continue
            if kind == "frontier" and "efficient" not in row:
                continue
            unit = row.get("design")
            if kind == "doses":
                unit = row["dose_series"]
            if kind == "frontier":
                unit = row["cohort"]
            if kind == "association":
                unit = (unit, row["characteristic"])
            if kind in ("changes", "directions", "heterogeneity"):
                unit = tuple(row["datasets"])
            groups[row["metric"], row["grade"], row["compatibility"], unit].append((i, row))
        if groups:
            series = max(groups.values(), key=len)
            if kind != "doses" or len({r["ratio"] for _, r in series}) >= 2:
                yield kind, series


def _heat(ax: Any, data: list[list[float]], columns: list[str], labels: list[str]) -> None:
    """Display signed values with a shared symmetric scale and explicit missing cells."""
    limit = max([abs(v) for row in data for v in row if np.isfinite(v)] or [1]) or 1
    ax.imshow(data, aspect="auto", cmap="BrBG", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(columns)), [label_text(x, 18) for x in columns], rotation=24, ha="right")
    ax.set_yticks(range(len(labels)), [label_text(x, 36) for x in labels])
    for y, row in enumerate(data):
        for x, value in enumerate(row):
            ax.text(
                x,
                y,
                f"{value:.3g}" if np.isfinite(value) else "n/a",
                ha="center",
                va="center",
                color="white" if abs(value) > limit * 0.6 else INK,
                fontsize=9,
            )


def _site(site: str) -> str:
    return label_text(Path(site).name, 10) + " " + token(site)[:5]


def _draw(ax: Any, kind: str, rows: list[Record]) -> str:
    """Return the panel-specific interpretation and limits of the visible evidence."""
    first = rows[0]
    if kind == "eligibility":
        labels = [r["study"] for r in rows]
        _heat(ax, [[float(r["supported"]), float(r["excluded"])] for r in rows], ["Supported", "Unavailable"], labels)
        return "Counts of report rows, including explicit exclusion records"
    if kind in ("changes", "directions"):
        sites = first["datasets"][:8]
        data = []
        for row in rows:
            values = [row["site_effects"][s]["improvement"] for s in sites]
            if kind == "directions":
                values = [
                    float(np.sign(v)) if abs(v) > row["threshold"] + (ulp(1.0) if row["threshold"] else 0) else 0.0
                    for v in values
                ]
            data.append(values)
        _heat(ax, data, [_site(s) for s in sites], [f"{r['factor']} / {r['after']} / {r['design'][:6]}" for r in rows])
        return (
            f"{len(sites)} of {len(first['datasets'])} datasets. Positive favors candidate. Zero indicates no change or"
            " neutrality."
        )
    if kind == "correlations":
        sites = sorted({r[k] for r in rows for k in ("first", "second")})
        lookup = {frozenset((r["first"], r["second"])): r["spearman"] for r in rows}
        matrix = np.array([[lookup.get(frozenset((a, b))) for b in sites] for a in sites], dtype=float)
        _heat(ax, matrix.tolist(), list(map(_site, sites)), list(map(_site, sites)))
        return (
            f"Spearman rank correlation for {len(sites)} of {len(first['datasets'])} datasets. Diagonal and unavailable"
            " pairs are marked n/a."
        )
    if kind == "interaction":
        _heat(
            ax,
            [[r["value"]] for r in rows],
            ["Signed contrast"],
            [f"Run {r['run']} / {token(r['corners'])[:6]}" for r in rows],
        )
        return "Differences of differences within one dataset and factor specification"
    if kind == "forest":
        z = norm.isf((1 - first["confidence"]) / 2)
        support = first["support"][:10]
        for i, p in enumerate(support):
            ax.errorbar(p["effect"], i, xerr=z * sqrt(p["sampling"]["variance"]), fmt="o", color=TEAL)
        ax.plot(first["interval"], [len(support)] * 2, color=RUST, lw=3)
        ax.scatter([first["estimate"]], [len(support)], marker="D", color=RUST)
        ax.set_yticks(range(len(support) + 1), [_site(p["dataset"]) for p in support] + ["Pooled"])
        ax.axvline(0, color=INK, lw=0.8)
        return (
            f"{first['confidence']:.1%} intervals. Normal approximation for sources. Adjusted t for pooled effect."
            f" {len(support)} of {len(first['support'])} shown."
        )
    if kind == "critical":
        methods = first["methods"]
        k, n = len(methods), len(first["datasets"])
        width = float(studentized_range.ppf(0.95, k, np.inf)) * sqrt(k * (k + 1) / (12 * n))
        ax.scatter(first["mean_ranks"], range(k), color=TEAL)
        ax.plot([1, 1 + width], [k, k], color=RUST, lw=3)
        ax.set_yticks(range(k + 1), [label_text(m, 30) for m in methods] + ["Critical difference"])
        ax.set_xlabel("Mean rank (lower is better)")
        return f"Nemenyi, family alpha 0.05, {n} independent sources. Exploratory follow-up to adjusted Friedman test."
    if kind == "heterogeneity":
        for i, row in enumerate(rows):
            if row["tau_squared_interval"]:
                ax.plot(row["tau_squared_interval"], [i, i], color=TEAL)
            ax.scatter([row["tau_squared"]], [i], color=INK)
        ax.set_yticks(range(len(rows)), [r["design"][:10] for r in rows])
        return f"Tau squared and {first['confidence']:.1%} Q-profile intervals where defined"
    if kind == "influence":
        ax.barh(range(len(rows)), [r["change"] for r in rows], color=TEAL)
        ax.set_yticks(range(len(rows)), [_site(r["excluded"]) for r in rows])
        return "Signed change in equal-dataset mean after omission. Two-site comparisons are limited."
    if kind == "doses":
        ax.scatter([r["ratio"] for r in rows], [r["improvement"]["mean"] for r in rows], color=TEAL)
        ax.set_xlabel("Recorded augmentation ratio")
        ax.set_ylabel("Mean improvement")
        return "Common reference observations only. No interpolation."
    if kind == "association":
        points = first["points"]
        ax.scatter([p["value"] for p in points], [p["improvement"] for p in points], color=TEAL)
        ax.set_xlabel(first["characteristic"].replace("_", " "))
        ax.set_ylabel("Direction-adjusted improvement")
        return f"{len(points)} recorded datasets, {len(first['missing'])} missing. Exploratory association only."
    for point in rows:
        ax.scatter(
            [point["seconds_per_sample"]],
            [point["score"]],
            marker="D" if point["efficient"] else "o",
            color=TEAL if point["efficient"] else RUST,
        )
    ax.set_xlabel(first["timing"].split("_")[0].title() + " seconds per sample (lower is better)")
    ax.set_ylabel(label_text(first["metric"]))
    return "Diamonds are Pareto efficient within this matched cohort. Circles are dominated."


def _correlations(series: list[tuple[int, Record]]) -> list[tuple[int, Record]]:
    """Select endpoints together and cite only the pairs actually displayed."""
    selected: set[str] = set()
    for _, row in sorted(series, key=lambda pair: pair[1]["spearman"] is None):
        endpoints = {row["first"], row["second"]}
        if len(selected | endpoints) <= 8:
            selected.update(endpoints)
        if len(selected) == 8:
            break
    return [(i, r) for i, r in series if {r["first"], r["second"]} <= selected]


def render(folder: Path, tables: Mapping[str, Sequence[Record]], formats: list[str]) -> list[Record]:
    """Write deterministic PNG and SVG previews with source indices."""
    catalog = []
    for kind, series in _panels(tables):
        table, title = PANELS[kind]
        selected = series if kind == "eligibility" else series[:12]
        if kind == "correlations":
            selected = _correlations(series)
        rows = [r for _, r in selected]
        first = rows[0]
        figure = Figure(figsize=(12, max(6.6, len(rows) * 0.48) if kind == "eligibility" else 6.6), dpi=180)
        try:
            ax = figure.subplots()
            figure.subplots_adjust(left=0.30, right=0.95, bottom=0.25, top=0.79)
            note = _draw(ax, kind, rows)
            metric = first.get("metric", "coverage")
            grade = first.get("grade", "mixed")
            evidence = "Inferential" if kind in ("critical", "forest", "heterogeneity") else "Descriptive"
            count = len(first.get("datasets", []))
            subtitle = f"{evidence}   /   Grade {grade}   /   {len(rows)} of {len(series)} rows   /   "
            subtitle += f"{count} datasets   /   " if count else ""
            subtitle += measure(metric) if kind != "eligibility" else "Availability by study"
            figure.text(0.05, 0.915, title, fontsize=18, weight="bold")
            figure.text(0.05, 0.855, subtitle, fontsize=10, color=TEAL)
            figure.text(0.05, 0.07, note, fontsize=10)
            figure.text(
                0.05, 0.028, "Observed evidence only. No causal inference. Missing designs are omitted.", fontsize=9
            )
            files = []
            for ext in sorted(set(formats)):
                if ext not in ("svg", "png"):
                    raise ValueError("Unsupported plot format")
                name = f"shared-{kind}-{token([table, metric])[:10]}.{ext}"
                figure.savefig(folder / name, bbox_inches="tight", metadata={"Date": None} if ext == "svg" else {})
                files.append(name)
            catalog.append(
                dict(
                    title=title,
                    kind="shared_" + kind,
                    metric=metric,
                    files=files,
                    table=table,
                    rows=[i + 1 for i, _ in selected],
                    available=len(series),
                )
            )
        finally:
            figure.clear()
    return catalog
