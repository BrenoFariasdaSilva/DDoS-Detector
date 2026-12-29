"""Bounded interactive panels drawn exclusively from published scientific evidence."""

from html import escape
from math import sqrt
from pathlib import Path

import plotly.graph_objects as go
from scipy.stats import norm, studentized_range

from .ablation_source import Row

TEAL = "#159982"
RUST = "#D8804B"


def _name(value: object) -> str:
    return escape(Path(str(value)).name[:36])


def panel(table: str, records: list[Row]) -> tuple[str, go.Figure, str] | None:
    """Keep one metric, grade and compatibility stratum. Never impute missing estimates."""
    rows = records[:24]
    if not rows:
        return None
    first = rows[0]
    keys = ("metric", "grade", "compatibility")
    rows = [r for r in rows if all(r.get(k) == first.get(k) for k in keys)]
    fig = go.Figure()
    caption = "The chart uses published values in table order."
    labels = [f"{i} · " + _name(r.get("candidate_model", r.get("factor", "Design"))) for i, r in enumerate(rows, 1)]
    if table.startswith("CD01") and isinstance(first.get("site_effects"), dict):
        title = "Improvement by dataset"
        sites = list(first["site_effects"])[:10]
        z = [[r["site_effects"].get(site, {}).get("improvement") for site in sites] for r in rows]
        fig.add_trace(
            dict(
                type="heatmap",
                x=[f"{i} · {_name(s)}" for i, s in enumerate(sites, 1)],
                y=labels,
                z=z,
                zmid=0,
                colorscale=[[0, RUST], [0.5, "#F4F4EB"], [1, TEAL]],
                texttemplate="%{z:.3g}",
                hoverongaps=False,
            )
        )
        caption = "Positive values favor the candidate. Blank cells indicate missing evidence. Up to ten datasets."
    elif table.startswith("CD02") or table == "Scientific_Eligibility":
        eligible = table == "Scientific_Eligibility"
        title = "Scientific eligibility" if eligible else "Direction consistency"
        if eligible:
            labels = [_name(r["study"]) for r in rows]
        fields = ("supported", "excluded") if eligible else ("improved", "neutral", "worsened")
        for field, color in zip(fields, [TEAL, "#9BAAB8", RUST]):
            fig.add_trace(
                dict(
                    type="bar",
                    y=labels,
                    x=[r[field] for r in rows],
                    name=field.title(),
                    orientation="h",
                    marker_color=color,
                )
            )
        fig.update_layout(barmode="stack", xaxis_title="Evidence rows" if eligible else "Datasets")
    elif table == "Classifier_Rank_Correlations":
        title = "Classifier rank agreement"
        rows = [r for r in rows if r.get("spearman") is not None]
        fig.add_trace(
            dict(
                type="bar",
                x=[r["spearman"] for r in rows],
                y=[f"{i} · {_name(r['first'])} / {_name(r['second'])}" for i, r in enumerate(rows, 1)],
                orientation="h",
            )
        )
        fig.update_xaxes(range=[-1, 1], title="Spearman correlation")
    elif table == "Classifier_Ranking_Consistency" and first.get("methods"):
        title = "Mean classifier ranks"
        methods = first["methods"]
        if len(methods) > 12 or len(first["mean_ranks"]) != len(methods):
            return None
        fig.add_trace(dict(type="scatter", y=[_name(m) for m in methods], x=first["mean_ranks"], mode="markers"))
        caption = "First eligible design. Lower ranks are better."
        if first.get("friedman_holm") is not None and first["friedman_holm"] < 0.05 and not first.get("has_ties", True):
            k, n = len(methods), len(first["datasets"])
            critical = float(studentized_range.ppf(0.95, k, float("inf"))) * sqrt(k * (k + 1) / (12 * n))
            fig.add_trace(dict(type="scatter", y=["Critical difference"] * 2, x=[1, 1 + critical], mode="lines"))
            caption += " Exploratory Nemenyi interval at family alpha 0.05."
    elif table.startswith("CD07") and isinstance(first.get("improvement"), dict):
        title = "Observed dose response"
        rows = [r for r in rows if r.get("dose_series") == first.get("dose_series")]
        fig.add_trace(
            dict(
                type="scatter", x=[r["ratio"] for r in rows], y=[r["improvement"]["mean"] for r in rows], mode="markers"
            )
        )
        fig.update_layout(xaxis_title="Augmentation ratio", yaxis_title="Mean improvement")
    elif table.startswith("CD14"):
        support = next((r for r in rows if r.get("status") == "estimated" and r.get("support")), None)
        if not support:
            return None
        title = "Source effects and pooled estimate"
        z = norm.isf((1 - support["confidence"]) / 2)
        values = support["support"][:10]
        fig.add_trace(
            dict(
                type="scatter",
                x=[r["effect"] for r in values],
                y=[_name(r["dataset"]) for r in values],
                error_x=dict(type="data", array=[z * sqrt(r["sampling"]["variance"]) for r in values]),
                mode="markers",
            )
        )
        fig.add_trace(dict(type="scatter", x=support["interval"], y=["Pooled"] * 2, mode="lines", line_color=RUST))
        fig.add_trace(
            dict(
                type="scatter",
                x=[support["estimate"]],
                y=["Pooled"],
                mode="markers",
                marker_symbol="diamond",
                marker_color=RUST,
            )
        )
        fig.add_vline(x=0, line_dash="dot")
        caption = (
            f"{support['confidence']:.1%} intervals for the first eligible design. Up to ten sources and adjusted t"
            " pooling."
        )
    elif table.startswith("CD13"):
        title = "Between-source variance"
        for r in rows:
            if r.get("status") == "estimated" and r.get("tau_squared") is not None:
                name = _name(r["design"])[:12]
                fig.add_trace(dict(type="scatter", x=[r["tau_squared"]], y=[name], mode="markers"))
                if r.get("tau_squared_interval"):
                    fig.add_trace(dict(type="scatter", x=r["tau_squared_interval"], y=[name] * 2, mode="lines"))
        caption = "Tau squared with Q-profile intervals where available."
    elif table.startswith("CD15"):
        title = "Sensitivity to dataset omission"
        rows = [r for r in rows if r.get("exclusion") == "dataset" and r.get("change") is not None]
        fig.add_trace(
            dict(
                type="bar",
                x=[r["change"] for r in rows],
                y=[f"{i} · {_name(r['excluded'])}" for i, r in enumerate(rows, 1)],
                orientation="h",
            )
        )
        caption = "Change in the equal-dataset mean when omitting each indicated dataset."
    elif table.startswith("CD16") and len(first.get("points") or []) >= 2:
        title = "Dataset characteristics and improvement"
        pts = first["points"][:100]
        fig.add_trace(
            dict(type="scatter", x=[r["value"] for r in pts], y=[r["improvement"] for r in pts], mode="markers")
        )
        fig.update_layout(xaxis_title=_name(first["characteristic"]), yaxis_title="Improvement")
        caption = "Exploratory association for one design. No causal interpretation."
    elif table.startswith("CD12") and "efficient" in first:
        title = "Predictive performance and cost"
        rows = [r for r in rows if r.get("cohort") == first.get("cohort") and r.get("timing") == first.get("timing")]
        fig.add_trace(
            dict(
                type="scatter",
                x=[r["seconds_per_sample"] for r in rows],
                y=[r["score"] for r in rows],
                mode="markers",
                marker_symbol=["diamond" if r["efficient"] else "circle" for r in rows],
            )
        )
        fig.update_xaxes(title="Seconds per sample")
        caption = "Diamonds mark published Pareto-efficient observations in the selected cohort."
    elif table == "interactions" and "Delta" in first:
        title = "Controlled interaction contrasts"
        fig.add_trace(dict(type="bar", y=labels, x=[r["Delta"] for r in rows], orientation="h"))
        caption = "Differences of differences. Inspect the four corner identities in each source row."
    else:
        return None
    if not rows or not fig.data:
        return None
    fig.update_layout(
        height=max(290, min(650, 150 + len(rows) * 30)),
        margin=dict(l=12, t=18, b=45, r=15),
        showlegend=table.startswith("CD02") or table == "Scientific_Eligibility",
        legend=dict(orientation="h"),
    )
    return title, fig, caption
