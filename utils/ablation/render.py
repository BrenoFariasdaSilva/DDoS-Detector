"""Render deterministic, headless evidence panels without registering pyplot figures."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from utils.stacking.statistics_identity import token

from .cross_dataset import plots
from .effects import Record
from .figures import MAX_LABELS, label_text, measure, selected_panels

NAVY = "#19334A"
TEAL = "#00766C"
RUST = "#AC4622"
TITLES = {
    "contribution": "Component contributions",
    "class": "Per-class differences",
    "sensitivity": "Augmentation sensitivity",
    "interval": "Independent-source bootstrap intervals",
    "efficiency": "Computational cost differences",
    "coverage": "Experiment coverage",
    "cross_dataset": "Shared design across datasets",
    "stability": "Run-to-run standard deviation",
    "feature_reduction": "Feature reduction and score change",
    "xai_agreement": "Group removal and recorded importance",
    "interactions": "Controlled differences of differences",
    "pareto": "Score and cost within one cohort",
    "optimization_convergence": "Recorded optimization history",
    "generator_convergence": "Recorded generator history",
}


def _categorical(ax: Any, rows: list[Record]) -> None:
    first = rows[0]
    kind = first["kind"]
    labels = []
    ax.axvline(0, color=NAVY, linewidth=0.9)
    for i, item in enumerate(rows):
        y = item["y"]
        detail = "\n" + item["endpoints"] if "endpoints" in item else ""
        labels.append(f"{item['index'] + 1}  {label_text(item['label'], 36)}{detail}")
        if "interval" in item:
            low, high = item["interval"]
            ax.plot([low, high], [i, i], color=TEAL, lw=2.5, marker="|", ms=10)
        else:
            ax.plot([0, y], [i, i], color="#99ACBB", lw=2)
        ax.scatter([y], [i], marker="o" if y >= 0 else "D", s=54, color=TEAL if y >= 0 else RUST, zorder=4)
        ax.text(1.02, i, f"{y:+.4g}   {item['support']}", transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    axis = measure(first["metric"])
    if kind == "coverage":
        ax.set_xlim(-0.02, 1.02)
        axis = "Completed / eligible tasks"
    elif kind == "stability":
        axis = "Standard deviation in " + first["metric"].replace("_", " ") + " units (lower is steadier)"
    else:
        axis = "Difference in " + axis
    ax.set_xlabel(axis, labelpad=10)
    ax.grid(axis="x", color="#DFE7ED")


def _scatter(ax: Any, rows: list[Record]) -> None:
    first = rows[0]
    kind = first["kind"]
    metric = first["metric"]
    x = [p["x"] for p in rows]
    y = [p["y"] for p in rows]
    if kind == "pareto":
        for flag, color, shape, name in ((False, "#75899C", "o", "Dominated"), (True, TEAL, "D", "Efficient")):
            points = [(p["x"], p["y"]) for p in rows if p["efficient"] == flag]
            if points:
                xs, ys = zip(*points, strict=True)
                ax.scatter(xs, ys, c=color, marker=shape, label=name)
        ax.legend(frameon=False)
        ax.set_xlabel(first["group"][1].replace("_", " ") + " (seconds, lower is better)")
        ax.set_ylabel(measure(metric))
    elif kind.endswith("convergence"):
        ax.scatter(x, y, s=18, c=TEAL)
        ax.set_xlabel("Recorded step")
        ax.set_ylabel(label_text(metric, 30) + " (recorded units)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.axhline(0, color=NAVY, lw=0.9)
        ax.scatter(x, y, c=TEAL, alpha=0.8)
        if kind == "sensitivity":
            ax.set_xlabel(f"Augmentation ratio relative to {first['group'][1]} (grade {first['group'][2]})")
        else:
            ax.set_xlabel("Fraction of features removed" if kind == "feature_reduction" else "Recorded importance")
        ax.set_ylabel("Change in " + measure(metric))
    ax.grid(color="#DFE7ED")


def render(folder: Path, tables: Mapping[str, Sequence[Record]], formats: list[str]) -> list[Record]:
    """Link every panel to its table, metric and displayed row numbers in the manifest."""
    catalog = []
    with rc_context(
        {
            "svg.hashsalt": "ablation",
            "svg.fonttype": "none",
            "text.parse_math": False,
            "text.usetex": False,
            "font.family": "DejaVu Sans",
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        for panel, available in selected_panels(tables, bounded=True):
            first = panel[0]
            kind = first["kind"]
            scatter = "x" in first
            rows = panel if scatter else panel[:MAX_LABELS]
            height = 5.6 if scatter else max(3.7, 2.6 + len(rows) * 0.56)
            figure = Figure(figsize=(12, height), dpi=200)
            try:
                ax = figure.subplots()
                figure.subplots_adjust(
                    left=0.14 if scatter else 0.34,
                    right=0.95 if scatter else 0.79,
                    top=1 - 1.05 / height,
                    bottom=1.05 / height,
                )
                ax.set_axisbelow(True)
                title = TITLES[kind]
                figure.text(0.045, 1 - 0.43 / height, title, fontsize=18, weight="bold")
                group = first.get("group")
                context = f"  |  group {token(group)[:10]}" if group else ""
                subtitle = f"{label_text(first['metric'], 35)}  /  {len(rows)} of {available} points{context}"
                figure.text(0.045, 1 - 0.74 / height, subtitle, fontsize=10, color=TEAL)
                if scatter:
                    _scatter(ax, rows)
                else:
                    _categorical(ax, rows)
                note = "Observed values. No causal inference. Row references and selection details are in the manifest."
                figure.text(0.045, 0.18 / height, note, fontsize=9, color="#475D70")
                stem = f"{kind}-{token([kind, first['metric'], group])[:12]}"
                files = []
                for ext in sorted(set(formats)):
                    if ext not in {"png", "svg"}:
                        raise ValueError("Unsupported plot format")
                    name = f"{stem}.{ext}"
                    meta: Record = {"Title": title, "Description": subtitle + " | " + note}
                    if ext == "svg":
                        meta["Date"] = None
                    figure.savefig(folder / name, metadata=meta, bbox_inches="tight", pad_inches=0.2)
                    files.append(name)
                catalog.append(
                    dict(
                        title=title,
                        kind=kind,
                        metric=first["metric"],
                        files=files,
                        table=first["table"],
                        group=group,
                        rows=[p["index"] + 1 for p in rows],
                        available=available,
                    )
                )
            finally:
                figure.clear()
        catalog.extend(plots.render(folder, tables, formats))
    return catalog
