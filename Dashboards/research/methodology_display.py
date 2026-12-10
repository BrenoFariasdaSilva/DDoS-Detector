"""Table projection and interactive figures for methodology observations."""

import json
from pathlib import PurePosixPath
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from Dashboards.analytics import export_csv
from Dashboards.research import methodology_analysis as analysis
from Dashboards.research.exports import figure_bytes
from Dashboards.table_view import interactive_table
from Dashboards.theme import plotly_chart
from utils.stacking.statistics_analysis import DIRECTIONS, metric_value

level = analysis.level


def _widget_key(name):
    """Reset all methodology widgets without retaining browser-sent widget values."""
    return f"{name}:reset-{st.session_state.get('method-reset-generation', 0)}"


def _public_value(value, name=""):
    """Keep scientific scalars while omitting credential keys and private absolute paths."""
    lowered = name.casefold()
    if any(marker in lowered for marker in ("password", "secret", "credential", "api_key", "private_key")) or re.search(
        r"(^|_)token($|_)", lowered
    ):
        return "[redacted]"
    if isinstance(value, dict):
        return {key: _public_value(item, str(key)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_public_value(item) for item in value]
    if isinstance(value, str):
        stripped = value.strip()
        if PurePosixPath(stripped).is_absolute() or re.match(r"^[A-Za-z]:[\\/]", stripped):
            return "[absolute path omitted]"
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(value)
            except (ValueError, TypeError):
                return value
            if isinstance(parsed, (dict, list)):
                return json.dumps(_public_value(parsed), ensure_ascii=False, default=str)
    return value


def _frame(rows):
    frame = pd.DataFrame(rows) if rows else pd.DataFrame()
    for column in frame:
        frame[column] = frame[column].map(lambda value: _public_value(value, column))
        if frame[column].map(lambda value: isinstance(value, (dict, list, tuple))).any():
            frame[column] = frame[column].map(
                lambda value: (
                    json.dumps(value, ensure_ascii=False, default=str)
                    if isinstance(value, (dict, list, tuple))
                    else value
                )
            )
    return frame


def _csv(frame):
    return export_csv(frame.columns, frame.itertuples(index=False, name=None))


def _metric_label(metric):
    name = metric.replace("_", " ").title()
    unit = "seconds" if metric.endswith("_s") else "fraction (0–1)"
    return f"{name} ({unit}; {DIRECTIONS[metric]} is better)"


def _paired_chart(pairs, metric, dimension, baseline, rows, evidence, weight):
    """Render one requested view from exact paired observations."""
    choices = [
        "Sorted paired delta",
        "Baseline vs candidate",
        "Paired delta distribution",
        "Paired dumbbell",
        "Grouped baseline and candidate",
        "Per-run paired delta",
        "Classifier by feature heatmap",
    ]
    if dimension == "Augmentation" and baseline == "Original":
        choices.append("Augmentation dose response")
    chart_type = st.selectbox("Paired chart", choices, key=_widget_key("method-chart-type"))
    source_pairs = pairs
    if chart_type == "Augmentation dose response":
        source_pairs = []
        ratios = sorted(
            {level(row, "Augmentation") for row in rows if level(row, "Augmentation") != "Original"},
            key=lambda item: float(item.removeprefix("Augmented ")),
        )
        for ratio in ratios:
            try:
                found = analysis.analyze_pairs(rows, "Augmentation", "Original", ratio, weight=weight)["pairs"]
            except ValueError as error:
                st.warning(f"Dose response requires a narrower cohort: {error}")
                return
            if evidence == "Strict only":
                found = [pair for pair in found if pair["quality"] == "strict"]
            elif evidence == "Strict and historical":
                found = [pair for pair in found if pair["quality"] != "confounded"]
            source_pairs.extend(found)
    frame = _frame(source_pairs)
    delta = f"delta_{metric}"
    before, after = f"baseline_{metric}", f"candidate_{metric}"
    if frame.empty or delta not in frame:
        st.info("No metric-valid matched pairs for this chart.")
        return
    frame = frame.dropna(subset=[delta]).copy()
    if frame.empty:
        st.info("The matched pairs have no valid values for this metric.")
        return
    frame = frame.sort_values(["baseline_identity", "candidate_identity"], kind="stable")
    label = _metric_label(metric)
    if chart_type == "Augmentation dose response":
        frame["ratio"] = frame["candidate"].str.removeprefix("Augmented ").astype(float)
        grouped = frame.groupby("ratio", as_index=False).agg(delta=(delta, "mean"), n=(delta, "size"))
        figure = px.scatter(
            grouped,
            x="ratio",
            y="delta",
            hover_data=["n"],
            labels={
                "ratio": "Augmentation ratio (fraction of real training count)",
                "delta": f"Mean paired Δ {label}",
                "n": "Eligible pairs",
            },
        )
        st.caption(
            "Each point averages only observed same-run pairs at that ratio. Pair populations and n may differ;"
            " no values are interpolated at unobserved ratios."
        )
    elif chart_type == "Classifier by feature heatmap":
        if not {"classifier", "feature_set"}.issubset(frame.columns):
            st.info("Classifier and feature labels are unavailable for a heatmap.")
            return
        cells = frame.groupby(["classifier", "feature_set"], dropna=False)[delta].agg(["mean", "size"]).reset_index()
        values = cells.pivot(index="classifier", columns="feature_set", values="mean")
        counts = cells.pivot(index="classifier", columns="feature_set", values="size").reindex_like(values)
        figure = px.imshow(
            values,
            aspect="auto",
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            labels={"color": f"Mean paired Δ {label}"},
        )
        figure.update_traces(
            customdata=counts.to_numpy(),
            hovertemplate=(
                "Classifier: %{y}<br>Feature set: %{x}<br>Mean paired Δ: %{z}<br>Pairs: %{customdata}<extra></extra>"
            ),
        )
        st.caption(
            "Cells average complete eligible pairs equally; the hover shows pair count. Blank cells have no "
            "eligible pairs and are distinct from a zero delta."
        )
        with st.expander("Heatmap cell counts and values"):
            interactive_table(cells, key=_widget_key("method-heatmap-cells"), scope="Observed matched pairs per cell")
    elif chart_type == "Per-run paired delta":
        grouped = frame.groupby("experiment_run", as_index=False).agg(delta=(delta, "mean"), n=(delta, "size"))
        figure = px.line(
            grouped,
            x="experiment_run",
            y="delta",
            markers=True,
            hover_data=["n"],
            labels={
                "experiment_run": "Persisted run",
                "delta": f"Mean candidate − baseline {label}",
                "n": "Valid pairs",
            },
        )
        st.caption(
            "Each point is the mean of valid observed pairs within that run. Pair populations may differ across runs."
        )
    else:
        display = frame.head(500)
        if chart_type == "Sorted paired delta":
            display = display.sort_values(delta)
            display["pair"] = range(1, len(display) + 1)
            figure = px.bar(
                display,
                x="pair",
                y=delta,
                color="quality",
                hover_data=["baseline_identity", "candidate_identity", "experiment_run"],
                labels={
                    "pair": "Observed pair, sorted by delta",
                    delta: f"Candidate − baseline {label}",
                    "quality": "Evidence",
                },
            )
        elif chart_type == "Baseline vs candidate":
            figure = px.scatter(
                display,
                x=before,
                y=after,
                color="quality",
                hover_data=["baseline_identity", "candidate_identity", "experiment_run"],
                labels={before: f"Baseline {label}", after: f"Candidate {label}", "quality": "Evidence"},
            )
            extent = [
                min(display[before].min(), display[after].min()),
                max(display[before].max(), display[after].max()),
            ]
            figure.add_shape(
                type="line",
                x0=extent[0],
                y0=extent[0],
                x1=extent[1],
                y1=extent[1],
                line={"dash": "dash", "color": "gray"},
            )
        elif chart_type == "Grouped baseline and candidate":
            display = display.reset_index(drop=True)
            display["pair"] = range(1, len(display) + 1)
            scores = display.melt(
                id_vars=["pair", "quality", "experiment_run"],
                value_vars=[before, after],
                var_name="methodology",
                value_name="score",
            )
            scores["methodology"] = scores["methodology"].map({before: "Baseline", after: "Candidate"})
            figure = px.bar(
                scores,
                x="pair",
                y="score",
                color="methodology",
                barmode="group",
                hover_data=["quality", "experiment_run"],
                labels={"pair": "Observed pair", "score": label},
            )
        elif chart_type == "Paired dumbbell":
            figure = go.Figure()
            lines_x = [
                value for pair in display[[before, after]].itertuples(index=False, name=None) for value in (*pair, None)
            ]
            lines_y = [value for position in range(1, len(display) + 1) for value in (position, position, float("nan"))]
            figure.add_trace(
                go.Scatter(
                    x=lines_x,
                    y=lines_y,
                    mode="lines",
                    showlegend=False,
                    line={"color": "#778899"},
                    hoverinfo="skip",
                )
            )
            for column, name in ((before, "Baseline"), (after, "Candidate")):
                figure.add_trace(
                    go.Scatter(
                        x=display[column],
                        y=list(range(1, len(display) + 1)),
                        mode="markers",
                        name=name,
                        customdata=display[["quality", "experiment_run"]].to_numpy(),
                        hovertemplate=(
                            f"{name} · {label}: %{{x}}<br>Pair %{{y}} · evidence %{{customdata[0]}}"
                            " · run %{customdata[1]}<extra></extra>"
                        ),
                    )
                )
            figure.update_layout(
                xaxis_title=label, yaxis_title="Observed pair", height=max(350, min(900, len(display) * 18))
            )
        else:
            figure = px.box(
                display,
                y=delta,
                points="all",
                color="quality",
                labels={delta: f"Candidate − baseline {label}", "quality": "Evidence"},
            )
        if len(frame) > 500:
            st.caption(
                f"Chart shows the first 500 of {len(frame):,} deterministic pairs. Table and CSV contain all pairs."
            )
    plotly_chart(figure, width="stretch", key=_widget_key("method-paired-chart"))
    with st.expander("Publication figure export"):
        format_name = st.selectbox("Figure format", ("png", "svg", "pdf"), key=_widget_key("method-figure-format"))
        if st.button("Prepare figure", key=_widget_key("method-prepare-figure")):
            try:
                rendered = figure_bytes(figure, format_name)
            except (ValueError, RuntimeError, OSError, ImportError) as error:
                st.warning(f"Static figure unavailable: {error}")
            else:
                st.download_button("Download figure", rendered, f"methodology-pairs.{format_name}", on_click="ignore")


def _absolute_heatmap(rows, metric, selected_runs):
    """Show observed absolute values in a locked run, ratio and HPO slice."""
    run = st.selectbox("Heatmap run", selected_runs, key=_widget_key("method-absolute-run"))
    scoped = [row for row in rows if row["experiment_run"] == run]
    ratios = sorted(
        {str(row.get("augmentation_ratio")) for row in scoped if row.get("augmentation_ratio") not in (None, "")}
    )
    ratio = (
        st.selectbox("Heatmap augmentation ratio", ratios, key=_widget_key("method-absolute-ratio")) if ratios else None
    )
    scoped = [row for row in scoped if str(row.get("augmentation_ratio")) == ratio]
    modes = sorted({str(row.get("hyperparameter_mode")) for row in scoped if row.get("hyperparameter_mode")})
    mode = st.selectbox("Heatmap hyperparameters", modes, key=_widget_key("method-absolute-hpo")) if modes else None
    scoped = [row for row in scoped if str(row.get("hyperparameter_mode")) == mode]
    values = [
        {
            "classifier": row.get("model_name"),
            "feature_set": row.get("feature_set"),
            "value": value,
            "identity": row.get("cache_identity"),
            "experiment_run": run,
        }
        for row in scoped
        if (value := metric_value(row, metric)) is not None and row.get("model_name") and row.get("feature_set")
    ]
    frame = _frame(values)
    st.caption(
        f"Observed {metric} for run {run}, ratio {ratio or 'unavailable'}, HPO {mode or 'unavailable'}; "
        "each cell is an arithmetic mean of recorded observations in this slice. Blank cells have no valid metric."
    )
    if frame.empty:
        st.info("No valid observed metric in this locked heatmap slice.")
        return
    cells = frame.groupby(["classifier", "feature_set"], dropna=False)["value"].agg(["mean", "size"]).reset_index()
    values_grid = cells.pivot(index="classifier", columns="feature_set", values="mean")
    counts_grid = cells.pivot(index="classifier", columns="feature_set", values="size").reindex_like(values_grid)
    figure = px.imshow(
        values_grid,
        aspect="auto",
        color_continuous_scale="Viridis",
        zmin=0,
        zmax=1 if not metric.endswith("_s") else None,
        labels={"color": f"Mean {_metric_label(metric)}"},
    )
    figure.update_traces(
        customdata=counts_grid.to_numpy(),
        hovertemplate=(
            "Classifier: %{y}<br>Feature set: %{x}<br>Mean: %{z}<br>Observations: %{customdata}<extra></extra>"
        ),
    )
    plotly_chart(figure, width="stretch", key=_widget_key("method-absolute-heatmap"))
    interactive_table(cells, key=_widget_key("method:absolute-heatmap-cells"), scope="Observed values per cell")
    st.download_button(
        "Download complete absolute heatmap cells (CSV)", _csv(cells), "absolute-heatmap.csv", "text/csv"
    )
    with st.expander("Absolute heatmap figure export"):
        format_name = st.selectbox(
            "Heatmap figure format", ("png", "svg", "pdf"), key=_widget_key("method-absolute-format")
        )
        if st.button("Prepare heatmap figure", key=_widget_key("method-absolute-prepare")):
            try:
                rendered = figure_bytes(figure, format_name)
            except (ValueError, RuntimeError, OSError, ImportError) as error:
                st.warning(f"Static figure unavailable: {error}")
            else:
                st.download_button(
                    "Download heatmap figure", rendered, f"absolute-heatmap.{format_name}", on_click="ignore"
                )
