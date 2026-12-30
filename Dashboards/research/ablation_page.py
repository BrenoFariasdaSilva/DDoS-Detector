"""Interactive exploration of verified, results-only snapshots."""

from collections.abc import Callable
import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from Dashboards.readers import MAX_BYTES, safe_path
from Dashboards.research.ablation_index import PAGE_ROWS, ReportIndex, tags
from Dashboards.research.ablation_charts import panel
from Dashboards.research.ablation_history import resources, lifecycle
from Dashboards.research.ablation_source import (
    Row,
    REPORT_ERRORS,
    Snapshot,
    evidence_frame,
    discover_reports,
    load_report,
)
from Dashboards.research.contracts import Analysis
from Dashboards.research.exports import publication_bundle
from Dashboards.table_view import interactive_table
from Dashboards.theme import plotly_chart
from utils.stacking.statistics_analysis import DIRECTIONS

FIELDS = {
    "source_unit": "Source unit",
    "candidate_model": "Candidate classifier",
    "compatibility": "Compatibility",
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


SECTIONS = {
    "Overview": (),
    "Dataset Analysis": ("Effects", "Observations", "Datasets", "Run_", "Source_", "Experimental_"),
    "Component Contributions": ("CD01", "Effects", "interactions", "CD05", "CD06", "CD07", "CD08", "CD09"),
    "Cross-Dataset Analysis": ("CD", "Classifier_", "Cross_Dataset_", "cross_dataset", "Effects", "Scientific_"),
    "Statistical Evidence": ("CD13", "CD14", "CD15", "CD16", "CD17", "Classifier_", "Effects", "Statistical"),
    "Experimental Coverage": ("Study_", "Missing_", "Experimental_", "Run_", "Classifier_Ranking_Coverage", "CD18"),
    "Computational Efficiency": ("CD11", "CD12"),
    "Resource Consumption": (),
    "Snapshot History": (),
    "Storage and Retention": (),
    "Scientific Eligibility": ("Scientific_", "CD18", "Study_", "Missing_"),
    "Publication Exports": (),
}
MEMBERS = {
    "datasets": "Included dataset",
    "sources": "Included source",
    "eligibility": "Inference status",
    "paired_run": "Paired run",
}


def option_label(field: str, values: list[Any]) -> Callable[[Any], str]:
    """Keep full values server-side and distinguish datasets with the same basename."""
    if field not in {"dataset", "datasets"}:
        return str
    labels = {value: f"{i} · {Path(str(value).replace(chr(92), '/')).name}" for i, value in enumerate(values, 1)}
    return labels.__getitem__


def _indexed(snapshot: Snapshot, table: str, key: str) -> tuple[list[tuple[int, Row]], int, int]:
    index = st.session_state.get("_ablation_index")
    if index is None or index.key != (str(snapshot.root), snapshot.directory, table):
        if index is not None:
            index.close()
            del st.session_state["_ablation_index"]
        with st.spinner("Verifying the complete file and indexing on temporary disk…"):
            index = ReportIndex(snapshot, table)
            st.session_state["_ablation_index"] = index
    filters = {}
    choices = index.choices()
    with st.expander("Filter the full table"):
        columns = st.columns(3)
        for i, (field, options) in enumerate(choices.items()):
            selected = columns[i % 3].selectbox(
                {**FIELDS, **MEMBERS}[field],
                options[:100],
                index=None,
                key=key + "-index-" + field,
                placeholder="All",
                format_func=option_label(field, options[:100]),
            )
            if selected is not None:
                filters[field] = selected
        st.caption(
            "First 100 values per field. Search all values below. Run and dataset filters retain complete estimates."
        )
    left, right = st.columns([3, 1])
    search = left.text_input("Search the full table", max_chars=256, key=key + "-search")
    page_key = key + "-page-" + str((filters, search))
    requested = int(st.session_state.get(page_key, 1))
    total, items = index.query(filters, search, requested)
    pages = max(1, (total + PAGE_ROWS - 1) // PAGE_ROWS)
    if requested > pages:
        st.session_state[page_key] = pages
        total, items = index.query(filters, search, pages)
    page = right.number_input("Page", min_value=1, max_value=pages, key=page_key)
    noun = "row" if total == 1 else "rows"
    st.caption(
        f"{total:,} matching {noun} · Page {page:,} of {pages:,} · "
        "Charts and filtered downloads use this report page only."
    )
    return items, int(page), total


def _members(frame: pd.DataFrame, rows: dict[int, Row], key: str) -> pd.DataFrame:
    options: dict[str, dict[str, set[int]]] = {}
    for number, row in rows.items():
        for field, value in tags(row):
            if field in MEMBERS:
                options.setdefault(field, {}).setdefault(value, set()).add(number)
    if options:
        columns = st.columns(len(options))
        for column, (field, values) in zip(columns, options.items()):
            choice = column.selectbox(
                MEMBERS[field],
                sorted(values),
                index=None,
                key=key + field,
                placeholder="All",
                format_func=option_label(field, sorted(values)),
            )
            if choice is not None:
                frame = frame[frame["Source row"].isin(values[choice])]
        st.caption("Membership filters retain complete published estimates.")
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
                    format_func=option_label(field, values),
                )
                if selected:
                    frame = frame[frame[field].isin(selected)]
    return frame


def _chart(frame: pd.DataFrame, key: str) -> None:
    field = next((name for name in ("Mean", "Delta", "coverage", "standard_deviation") if name in frame), None)
    if not field or ("metric" in frame and frame["metric"].nunique() > 1):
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


def _downloads(
    snapshot: Snapshot,
    frame: pd.DataFrame,
    table: str,
    key: str,
    *,
    page: int | None = None,
    matches: int | None = None,
) -> None:
    with st.expander("Publication exports"):
        scope = "the filtered study" if page is None else f"report page {page:,}"
        if not frame.empty:
            st.caption(
                f"CSV and LaTeX include {len(frame):,} {'row' if len(frame) == 1 else 'rows'} from {scope}. "
                "Table controls and grid pagination do not change this bundle."
            )
        if not frame.empty and st.button("Prepare filtered bundle", key=key + "-prepare"):
            data = publication_bundle(
                Analysis(table, frame, note="Study selection before grid controls. Source row numbers are one-based."),
                dict(
                    snapshot=snapshot.version,
                    table=table,
                    scope="filtered_study" if page is None else "report_page",
                    report_page=page,
                    matching_source_rows=matches,
                    published_source_rows=snapshot.manifest["tables"][table]["rows"],
                ),
            )
            st.download_button(
                "Download CSV and LaTeX", data, "ablation.zip", mime="application/zip", on_click="ignore"
            )
        files = sorted(snapshot.manifest["files"])
        if files:
            st.caption("Original files are unfiltered. Each table file contains every published page of that table.")
            name = st.selectbox(
                "Original snapshot file", files, index=files.index("Summary.md") if "Summary.md" in files else 0
            )
            relative = f"{snapshot.directory}/{name}"
            if safe_path(snapshot.root, relative).stat().st_size > MAX_BYTES:
                st.info(
                    "For this large file, run make ablation-verify with the original scope and copy the verified file"
                    " locally."
                )
                st.code(relative + "\nSHA-256 " + snapshot.manifest["files"][name], language=None)
            elif st.button("Prepare original file", key=key + "-file"):
                st.download_button("Download original", snapshot.content(name), name, on_click="ignore")


def _show(snapshot: Snapshot, selector: Any) -> None:
    meta = snapshot.manifest
    specs = meta["tables"]
    for message in snapshot.diagnostics():
        st.warning(message)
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
    section = selector.selectbox("Explore", list(SECTIONS))
    if section == "Resource Consumption":
        resources(snapshot)
        return
    if section in ("Snapshot History", "Storage and Retention"):
        lifecycle(snapshot, section == "Storage and Retention")
        return
    if section == "Publication Exports":
        st.caption("Select original snapshot files below. For filtered exports, open a study table.")
        _downloads(snapshot, pd.DataFrame(), "", snapshot.version)
        return
    available = sorted(
        (name for name in specs if any(name + suffix in meta["files"] for suffix in (".csv", ".json"))),
        key=lambda name: (name != "Effects", name),
    )
    if not available:
        st.info("No machine-readable tables were exported. Enable JSON or CSV when publishing.")
        _downloads(snapshot, pd.DataFrame(), "", snapshot.version)
        return
    prefixes = SECTIONS[section]
    if prefixes:
        available = sorted(
            [name for name in available if name.startswith(prefixes)],
            key=lambda name: next(i for i, prefix in enumerate(prefixes) if name.startswith(prefix)),
        )
    if not available:
        st.info("No matching table was published for this report. Check Study Availability in Overview.")
        return
    default = 0
    if section == "Overview" and "Effects" in available and snapshot.exceeds_budget("Effects"):
        st.info("Select Effects to verify and browse the oversized table in pages of 100 rows.")
        if "Study_Availability" in available:
            default = available.index("Study_Availability")
    table = st.selectbox(
        "Study table",
        available,
        index=default,
        format_func=lambda k: k.replace("_", " ").title(),
        key=snapshot.version + section + "-study",
    )
    key = f"ablation-{snapshot.version}-{section}-{table}"
    page = matches = None
    if snapshot.exceeds_budget(table):
        items, page, matches = _indexed(snapshot, table, key)
        rows = dict(items)
        frame = evidence_frame(list(rows.values()), list(rows))
        if "metric" in frame and frame["metric"].nunique() > 1:
            st.caption("Select a single metric in the full-table filters to compare paired differences.")
    else:
        rows = dict(enumerate(snapshot.table(table), 1))
        frame = _members(evidence_frame(list(rows.values())), rows, key)
        frame = _filters(frame, key)
    if frame.empty:
        st.info("No eligible evidence for this selection. Check Study Availability and Missing Experiments.")
    else:
        records = [rows[n] for n in frame["Source row"].head(24)]
        if table == "interactions":
            records = [{str(k): v for k, v in r.items()} for r in frame.head(24).to_dict("records")]
        chart = panel(table, records) if table + ".json" in meta["files"] else None
        if chart:
            title, figure, caption = chart
            st.subheader(title)
            st.caption(caption + " Up to 24 rows from the first matching metric, grade and compatibility group.")
            plotly_chart(figure, key=key + "-chart", width="stretch")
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
    _downloads(snapshot, frame, table, key, page=page, matches=matches)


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
    except REPORT_ERRORS as error:
        st.error(
            "Cannot display this report. Check the snapshot or choose a smaller export, then refresh."
            f" {type(error).__name__}"
        )
