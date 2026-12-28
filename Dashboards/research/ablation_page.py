"""Interactive exploration of verified, results-only snapshots."""

import csv
import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from Dashboards.research.ablation_source import Row, Snapshot, discover_reports, load_report
from Dashboards.research.contracts import Analysis
from Dashboards.research.exports import publication_bundle
from Dashboards.table_view import interactive_table
from Dashboards.theme import plotly_chart
from utils.stacking.statistics_analysis import DIRECTIONS

FIELDS = {
    "metric": "Metric",
    "factor": "Component",
    "grade": "Evidence grade",
    "model_name": "Classifier",
    "label": "Class",
    "feature_set": "Feature set",
    "augmentation_ratio": "Augmentation ratio",
    "hyperparameter_mode": "Hyperparameters",
    "experiment_run": "Experiment run",
    "run": "Run",
    "status": "Status",
    "before": "Reference",
    "after": "Candidate",
    "dataset": "Dataset",
}


def _frame(rows: list[Row]) -> pd.DataFrame:
    """Serialize nested evidence without changing its numeric fields."""
    result = []
    for index, row in enumerate(rows, 1):
        base = {
            key: (
                json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else None if value == "" else value
            )
            for key, value in row.items()
        }
        base["Source row"] = index
        deltas = row.get("deltas")
        if isinstance(deltas, dict) and deltas:
            for metric, value in deltas.items():
                result.append({**base, "metric": metric, "Delta": value})
        else:
            result.append(base)
    frame = pd.DataFrame(result)
    for field in frame.select_dtypes(include="object"):
        if pd.api.types.infer_dtype(frame[field], skipna=True).startswith("mixed"):
            frame[field] = frame[field].astype("string")
    return frame


def _filters(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    fields = [field for field in FIELDS if field in frame and frame[field].nunique() > (0 if field == "metric" else 1)]
    if not fields:
        return frame
    data = frame
    columns = st.columns(min(4, len(fields)))
    for i, field in enumerate(fields):
        values = sorted(data[field].dropna().unique(), key=str)
        if not values:
            continue
        with columns[i % len(columns)]:
            if field == "metric":
                value = st.selectbox(FIELDS[field], values, key=f"{key}-{field}")
                frame = frame[frame[field] == value]
            elif len(values) > 1:
                selected = st.multiselect(
                    FIELDS[field],
                    values,
                    key=f"{key}-{field}",
                    placeholder="All",
                    format_func=(lambda v: Path(str(v)).name) if field == "dataset" else str,
                )
                if selected:
                    frame = frame[frame[field].isin(selected)]
    return frame


def _chart(frame: pd.DataFrame, key: str) -> None:
    field = next((name for name in ("Mean", "Delta", "coverage", "standard_deviation") if name in frame), None)
    if not field:
        return
    values = pd.to_numeric(frame[field], errors="coerce")
    subset = frame.loc[values.notna()].copy()
    if subset.empty:
        return
    cap = min(24, st.session_state.get("research_plot_rows", 24))
    shown = subset.head(cap)
    metric = str(shown["metric"].iloc[0]) if "metric" in shown else "coverage"
    delta = field in ("Mean", "Delta")
    title = "Paired differences" if delta else field.replace("_", " ").capitalize()
    direction = DIRECTIONS.get(metric, "higher") if delta else "higher" if field == "coverage" else "lower"
    st.subheader(title)
    st.caption(
        f"{len(shown):,} of {len(subset):,} rows in table order · {direction.capitalize()} is better"
        + (" · Candidate minus reference" if delta else "")
    )
    axis = metric.replace("_", " ") + (" (seconds)" if metric.endswith("_s") else " (native units)")
    labels = []
    hover = []
    for _, row in shown.iterrows():
        name = next((str(row[k]) for k in ("model_name", "label", "factor", "family") if k in row), "Observation")
        pair = f"  {str(row['before'])[:9]} → {str(row['after'])[:9]}" if "before" in row and "after" in row else ""
        labels.append(f"{int(row['Source row'])}  {html.escape(name[:16] + pair)}")
        hover.append(
            "<br>".join(
                html.escape(f"{k}: {Path(str(row[k])).name if k == 'dataset' else row[k]}")
                for k in ("before", "after", "grade", "Sample Count", "label", "run", "dataset")
                if k in row and pd.notna(row[k])
            )
        )
    x = values.loc[shown.index].tolist()
    fig = go.Figure(
        [
            dict(
                type="bar",
                x=x,
                y=labels,
                orientation="h",
                customdata=hover,
                marker_color=["#139B86" if value >= 0 else "#DE8743" for value in x],
                hovertemplate="%{y}<br>%{x:.6g}<br>%{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=max(290, len(shown) * 33 + 100),
        margin=dict(t=12, r=22, b=46, l=18),
        xaxis_title=axis,
        yaxis=dict(autorange="reversed", automargin=True),
        bargap=0.32,
    )
    plotly_chart(fig, key=key + "-chart", width="stretch")


def _downloads(snapshot: Snapshot, frame: pd.DataFrame, table: str, key: str) -> None:
    with st.expander("Publication exports"):
        if not frame.empty and st.button("Prepare filtered bundle", key=key + "-prepare"):
            data = publication_bundle(
                Analysis(table, frame, note="Filtered display rows. Source row numbers are one-based."),
                dict(snapshot=snapshot.version, table=table),
            )
            st.download_button(
                "Download CSV and LaTeX", data, "ablation.zip", mime="application/zip", on_click="ignore"
            )
        files = sorted(snapshot.manifest["files"])
        if files:
            name = st.selectbox(
                "Original snapshot file", files, index=files.index("Summary.md") if "Summary.md" in files else 0
            )
            if st.button("Prepare original file", key=key + "-file"):
                st.download_button("Download original", snapshot.content(name), name, on_click="ignore")


def _show(snapshot: Snapshot, selector: Any) -> None:
    meta = snapshot.manifest
    specs = meta["tables"]
    if message := snapshot.freshness():
        st.warning(message)
    if any("Run_Coverage." + extension in meta["files"] for extension in ("json", "csv")):
        runs = snapshot.table("Run_Coverage")
        partial = sum(row.get("status") == "partial" for row in runs)
        if partial:
            st.warning(f"Partial evidence in {partial} of {len(runs)} runs. Check Run Coverage for denominators.")
    metrics = st.columns(3)
    metrics[0].metric("Observations", f"{sum(item['observations'] for item in meta['datasets']):,}", border=True)
    metrics[1].metric("Effect estimates", f"{specs.get('Effects', {}).get('rows', 0):,}", border=True)
    metrics[2].metric("Source files", f"{specs.get('Source_Files', {}).get('rows', 0):,}", border=True)
    with st.expander("Evidence and provenance"):
        st.caption(f"Snapshot {snapshot.version} · {len(meta['files'])} published files")
        st.write(
            "Grade A requires verified matching. Grade B indicates partial matching. Grades C to E do not support"
            " paired estimates. Repeated runs do not establish independent source populations."
        )
        st.write(
            "Inspect Source Files for digests, Observations for record identities and Study Availability for missing"
            " evidence. Coverage precedes observation filters."
        )
        inventory = pd.DataFrame(meta["datasets"])[["dataset", "observations", "source_digest"]]
        inventory["dataset"] = inventory["dataset"].map(lambda v: Path(str(v)).name)
        interactive_table(inventory, key=snapshot.version + "-inventory", scope="Dataset provenance")
    available = sorted(
        (name for name in specs if any(name + suffix in meta["files"] for suffix in (".csv", ".json"))),
        key=lambda name: (name != "Effects", name),
    )
    if not available:
        st.info("No machine-readable tables were exported. Enable JSON or CSV when publishing.")
        _downloads(snapshot, pd.DataFrame(), "", snapshot.version)
        return
    table = selector.selectbox(
        "Study table", available, format_func=lambda k: k.replace("_", " ").title(), key=snapshot.version + "-study"
    )
    key = f"ablation-{snapshot.version}-{table}"
    frame = _filters(_frame(snapshot.table(table)), key)
    if frame.empty:
        st.info("No eligible evidence for this selection. Check Study Availability and Missing Experiments.")
    else:
        _chart(frame, key)
        st.subheader("Evidence table")
        display = frame.copy()
        if "dataset" in display:
            display["dataset"] = display["dataset"].map(lambda v: Path(str(v)).name)
        priority = [
            k
            for k in (
                "Source row",
                "model_name",
                "factor",
                "before",
                "after",
                "grade",
                "metric",
                "Mean",
                "Delta",
                "Sample Count",
            )
            if k in display
        ]
        interactive_table(
            display[priority + [k for k in display if k not in priority]], key=key + "-table", scope=table
        )
    _downloads(snapshot, frame, table, key)


def ablation_page(root: Path, scope: str) -> None:
    """Display current snapshot data without starting refresh jobs or reading experiment models."""
    st.html(
        '<div class="ddos-hero"><div class="ddos-eyebrow">Research workspace</div>'
        '<h1>Ablation Studies</h1><p>Compare matched results and trace changes back to recorded experiments.</p></div>'
    )
    try:
        reports = discover_reports(root, scope)
        if not reports:
            st.info(
                "No published ablation reports in this scope. Run make ablation against saved results, then refresh the"
                " inventory."
            )
            return
        left, right = st.columns(2)
        folder = left.selectbox("Report", list(reports))
        with st.spinner("Verifying the published snapshot…"):
            snapshot = load_report(root, folder)
        _show(snapshot, right)
    except (ValueError, OSError, KeyError, TypeError, OverflowError, RecursionError, csv.Error) as error:
        st.error(
            "Cannot display this report. Check the snapshot or choose a smaller export, then refresh."
            f" {type(error).__name__}"
        )
