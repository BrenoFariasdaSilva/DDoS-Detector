"""Reusable interactive views for persisted experiment observations."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from Dashboards.analytics import export_csv, summarize
from Dashboards.catalog import Artifact
from Dashboards.normalization import normalize_frame, numeric_series
from Dashboards.producer_charts import render_producer_charts
from Dashboards.provenance import verified_member
from Dashboards.profiles import METRIC_NOTES, PROFILES
from Dashboards.research.registry import analyze, analysis_providers
from Dashboards.research.filtering import select_observations, scientific_frame
from Dashboards.research.full_summary import grouped_full_summary
from Dashboards.research.render import render_analyses
from Dashboards.sqlite_reader import read_fitness
from Dashboards.table_cache import cached_table
from Dashboards.table_view import interactive_table
from Dashboards.readers import (
    json_records,
    read_bytes,
    read_json,
    parse_artifact_table,
)

MAX_PLOT_ROWS = 5_000


def inventory_frame(artifacts: list[Artifact]) -> pd.DataFrame:
    """Build a metadata-only inventory table."""
    return pd.DataFrame(
        [
            {
                "dataset": item.dataset,
                "producer": PROFILES[item.producer].title,
                "path": item.path,
                "kind": item.kind,
                "format": Path(item.path).suffix.lower(),
                "size_bytes": item.size_bytes,
                "size_mib": item.size_bytes / (1024**2),
                "modified_utc": pd.to_datetime(item.modified_ns, unit="ns", utc=True),
            }
            for item in artifacts
        ]
    )


def overview(artifacts: list[Artifact], *, key="overview") -> None:
    """Display artifact coverage and storage distribution."""
    frame = inventory_frame(artifacts)

    if frame.empty:
        st.info("No matching artifacts found.")
        return

    columns = st.columns(4)

    columns[0].metric("Dataset scopes", frame["dataset"].nunique())
    columns[1].metric("Producers", frame["producer"].nunique())
    columns[2].metric("Artifacts", len(frame))
    columns[3].metric("Storage", f"{frame['size_mib'].sum():,.1f} MiB")

    st.caption("Artifact counts are not counts of unique experiments.")

    by_producer = frame.groupby("producer", as_index=False).agg(
        artifacts=("path", "count"),
        size_mib=("size_mib", "sum"),
    )

    left, right = st.columns(2)

    with left:
        st.plotly_chart(
            px.bar(
                by_producer,
                x="producer",
                y="artifacts",
                title="Available artifacts by producer",
            ),
            width="stretch",
        )

    with right:
        st.plotly_chart(
            px.bar(
                by_producer,
                x="producer",
                y="size_mib",
                title="Storage by producer (MiB)",
            ),
            width="stretch",
        )

    st.subheader("Recently modified artifacts")
    interactive_table(
        frame.sort_values("modified_utc", ascending=False, kind="stable"),
        key=key,
        scope="Complete discovered inventory, initially most recently modified first",
        default_page_size=100,
    )


def converter_view(artifacts: list[Artifact], *, key="converter") -> None:
    """Show conversion inventory without reading raw data."""
    frame = inventory_frame(artifacts)

    if frame.empty:
        st.info("No converted dataset artifacts found.")
        return

    summary = frame.groupby("format", as_index=False).agg(
        files=("path", "count"), size_mib=("size_mib", "sum")
    )

    left, right = st.columns(2)

    with left:
        st.plotly_chart(
            px.bar(summary, x="format", y="files", title="File formats"),
            width="stretch",
        )

    with right:
        st.plotly_chart(
            px.bar(
                summary,
                x="format",
                y="size_mib",
                title="Converted storage (MiB)",
            ),
            width="stretch",
        )

    interactive_table(frame, key=key, scope="Discovered conversion inventory")

    st.caption(
        "Conversion success rates and row-level integrity require "
        "persisted conversion metadata. File existence is not proof."
    )


def filter_frame(
    frame: pd.DataFrame,
    dimensions: tuple[str, ...],
    key: str = "explorer",
) -> pd.DataFrame:
    """Filter available dimensions without changing the source data."""
    result = frame

    available = [
        name
        for name in dimensions
        if name in result.columns and 1 < result[name].nunique(dropna=True) <= 200
    ]

    if available:
        with st.expander("Observation filters", expanded=True):
            for column in dict.fromkeys(available):
                options = sorted(result[column].dropna().astype(str).unique())
                selected = st.multiselect(
                    column,
                    options,
                    key=f"filter-{key}-{column}",
                )

                if selected:
                    result = select_observations(result, {column: selected})

    return result


def table_dashboard(frame: pd.DataFrame, producer: str, *, key: str, filtered=False) -> None:
    """Provide exploration without combining unrelated artifact families."""
    profile = PROFILES[producer]

    if frame.empty:
        st.info("The selected result has no observations.")
        return

    if not filtered:
        frame = filter_frame(normalize_frame(frame, producer), profile.dimensions, key)

    st.metric("Selected observations", len(frame))

    if frame.empty:
        st.info("No observations match the selected filters.")
        return

    numeric = numeric_series(frame)
    render_producer_charts(frame, numeric, producer)

    if numeric:
        preferred = [name for name in profile.metrics if name in numeric]
        choices = list(dict.fromkeys(preferred + sorted(numeric)))

        metric = st.selectbox("Metric", choices)
        summary = summarize(numeric[metric].tolist())

        columns = st.columns(4)

        for column, key, label in zip(
            columns,
            ("mean", "std", "min", "max"),
            ("Mean", "Sample SD", "Minimum", "Maximum"),
        ):
            value = summary[key]
            column.metric(label, f"{value:,.6g}" if value is not None else "N/A")

        st.caption(
            f"Valid observations: {summary['valid']:,}; "
            f"missing or invalid: {summary['missing']:,}. "
            "These are descriptive statistics of the selected artifact."
        )

        plot = frame.head(MAX_PLOT_ROWS).copy()

        for name, values in numeric.items():
            plot[name] = values.loc[plot.index]

        if len(frame) > MAX_PLOT_ROWS:
            st.warning(
                f"Charts display the first {MAX_PLOT_ROWS:,} "
                "filtered observations. Summaries use all loaded rows."
            )

        left, right = st.columns(2)

        with left:
            st.plotly_chart(
                px.histogram(
                    plot,
                    x=metric,
                    title=f"{metric} distribution",
                ),
                width="stretch",
            )

        with right:
            st.plotly_chart(
                px.box(
                    plot,
                    y=metric,
                    title=f"{metric} variability",
                ),
                width="stretch",
            )

        st.subheader("Grouped comparison")

        groups = [
            name
            for name in dict.fromkeys(profile.dimensions)
            if name in frame.columns
            and name != metric
            and 1 < frame[name].nunique(dropna=True) <= 100
        ]

        if groups:
            group = st.selectbox("Group by", groups)

            grouped = (
                frame.assign(**{metric: numeric[metric]})
                .groupby(group, as_index=False, dropna=False)
                .agg(
                    mean=(metric, "mean"),
                    median=(metric, "median"),
                    valid=(metric, "count"),
                )
            )

            st.plotly_chart(
                px.bar(
                    grouped,
                    x=group,
                    y="mean",
                    hover_data=["median", "valid"],
                    title=f"Observed mean {metric} by {group}",
                ),
                width="stretch",
            )

            interactive_table(
                grouped,
                key=f"grouped:{key}:{metric}:{group}",
                scope="Descriptive summary of the selected observation cohort",
            )

            st.caption(
                "Grouping is descriptive. Differing run coverage, "
                "test populations or configurations may confound means."
            )

        if len(numeric) > 1:
            st.subheader("Metric relationships")

            second = st.selectbox(
                "Comparison metric",
                [name for name in choices if name != metric],
            )

            st.plotly_chart(
                px.scatter(
                    plot,
                    x=second,
                    y=metric,
                    title=f"{metric} versus {second}",
                ),
                width="stretch",
            )

            st.plotly_chart(
                px.scatter(
                    plot,
                    x=metric,
                    y=second,
                    marginal_x="histogram",
                    marginal_y="histogram",
                    title="Joint distribution",
                ),
                width="stretch",
            )

        ordering = [
            name
            for name in (
                "epoch",
                "generation",
                "experiment_run",
                "run_index",
                "n_components",
                "augmentation_ratio",
            )
            if name in numeric and name != metric
        ]

        if ordering:
            st.subheader("Ordered observations")
            x_axis = st.selectbox("Order by", ordering)

            st.plotly_chart(
                px.scatter(
                    plot,
                    x=x_axis,
                    y=metric,
                    title=f"{metric} by {x_axis}",
                ),
                width="stretch",
            )

            st.caption(
                "Points are individual observations; no interpolation "
                "or cross-configuration trajectory is inferred."
            )

    st.subheader("Data explorer")

    interactive_table(
        frame,
        key=f"explorer:{key}",
        scope="Loaded observations after cohort filters; may be a bounded preview",
    )
    st.caption("The cohort CSV below includes all loaded observations after observation filters, independently of table controls.")

    st.download_button(
        "Download complete loaded cohort CSV",
        data=export_csv(frame.columns, frame.itertuples(index=False, name=None)),
        file_name="filtered-results.csv",
        mime="text/csv",
    )

    st.caption("Downloads neutralize spreadsheet formula prefixes.")


def render_provider(artifact, frame, raw=None):
    """Compute only the chosen analytical family, with explicit large-report opt-in."""
    providers = analysis_providers(artifact.producer, frame, raw)
    if not providers:
        return
    provider = st.selectbox(
        "Scientific analysis family",
        providers,
        format_func=lambda item: (
            item.__name__.replace("_analyses", "").replace("_", " ").title()
        ),
        key=f"provider-{artifact.path}",
    )
    if len(frame) > 2000 and not st.checkbox(
        "Compute scientific analyses for this filtered report",
        key=f"large-{artifact.path}",
    ):
        st.caption(
            "Large reports are analyzed only on request; narrow filters for costly comparisons."
        )
        return
    render_analyses(provider(frame, raw), artifact.path)


def artifact_view(root: Path, artifact: Artifact) -> None:
    """Present a single explicitly selected result artifact."""
    st.caption(artifact.path)
    parts = Path(artifact.path).parts
    verified_content = None
    if artifact.producer == "stacking" and "statistics" in [
        part.casefold() for part in parts
    ]:
        index = next(
            i for i, part in enumerate(parts) if part.casefold() == "statistics"
        )
        manifest = Path(*parts[: index + 1], "Manifest.csv").as_posix()
        verified_content = verified_member(root, manifest, artifact.path)
        st.caption(
            "Statistics member checked against the completed manifest at read time."
        )

    if artifact.kind == "csv":
        table = (
            parse_artifact_table(verified_content, artifact.path)
            if verified_content is not None
            else cached_table(root, artifact.path)
        )

        if table.truncated:
            st.warning("Only the first 50,000 data rows were loaded into the preview.")
            with st.expander("Raw projected page from the complete bounded CSV"):
                columns = st.multiselect(
                    "Raw page columns",
                    table.columns,
                    default=list(table.columns)[:8],
                    key=f"raw-columns-{artifact.path}",
                )
                page = st.number_input(
                    "Raw page (1,000 rows)",
                    min_value=1,
                    step=1,
                    key=f"raw-page-{artifact.path}",
                )
                show_raw = st.checkbox(
                    "Read raw page", key=f"raw-read-{artifact.path}"
                )
            if columns and show_raw:
                from Dashboards.research.projected_page import projected_page

                content = (
                    verified_content
                    if verified_content is not None
                    else read_bytes(root, artifact.path)
                )
                total, rows = projected_page(content, artifact.path, columns, page)
                st.caption(
                    f"Raw page {page} of {max(1, (total + 999) // 1000)}; no preview filters applied."
                )
                interactive_table(
                    pd.DataFrame(rows, columns=columns),
                    key=f"raw:{artifact.path}:{page}",
                    scope="Only this projected raw page, not the full on-disk artifact",
                )

        full = normalize_frame(
            pd.DataFrame(table.rows, columns=table.columns), artifact.producer
        )
        frame = filter_frame(
            full,
            PROFILES[artifact.producer].dimensions,
            artifact.path,
        )
        if table.truncated:
            st.warning(
                "Cohort-based scientific analyses require a complete report; the explorer below is a preview."
            )
            metric = st.selectbox(
                "Full bounded CSV metric",
                table.columns,
                key=f"full-metric-{artifact.path}",
            )
            group_by = st.multiselect(
                "Group complete report by",
                [name for name in table.columns if name != metric],
                max_selections=4,
                key=f"full-group-{artifact.path}",
            )
            if st.checkbox(
                "Summarize entire bounded artifact", key=f"full-summary-{artifact.path}"
            ):
                content = (
                    verified_content
                    if verified_content is not None
                    else read_bytes(root, artifact.path)
                )
                st.caption(
                    "Full read-time snapshot; this summary does not apply preview filters."
                )
                interactive_table(
                    pd.DataFrame(
                        grouped_full_summary(
                            content,
                            artifact.path,
                            metric,
                            producer=artifact.producer,
                            group_by=group_by,
                        )
                    ),
                    key=f"full-summary:{artifact.path}:{metric}:{tuple(group_by)}",
                    scope="Complete bounded CSV summary; no preview filters applied",
                )
        else:
            scientific = scientific_frame(full, frame)
            if scientific is full and len(frame) != len(full):
                st.caption(
                    "Ranking/matrix scientific analysis retains complete artifact context; filters affect the explorer only."
                )
            render_provider(
                artifact,
                scientific,
                {"matrix_kind": "normalized_true"}
                if Path(artifact.path).name.endswith(
                    "confusion_matrix_normalized_true.csv"
                )
                else None,
            )
        table_dashboard(frame, artifact.producer, key=artifact.path, filtered=True)

    elif artifact.kind == "json":
        value = (
            json.loads(verified_content.decode("utf-8-sig"))
            if verified_content is not None
            else read_json(root, artifact.path)
        )
        render_provider(artifact, pd.DataFrame(), value)
        records = json_records(value)
        if len(records) == 50_000:
            st.warning(
                "JSON history reached the 50,000-record display limit; additional observations may exist."
            )

        if records:
            normalized = [
                {
                    key: (
                        json.dumps(item, ensure_ascii=False)
                        if isinstance(item, (list, dict))
                        else item
                    )
                    for key, item in record.items()
                }
                for record in records
            ]

            table_dashboard(pd.DataFrame(normalized), artifact.producer, key=artifact.path)

        else:
            st.info("Metadata-only artifact; no tabular schema inferred.")

        with st.expander("JSON metadata"):
            text = json.dumps(value, indent=2, ensure_ascii=False)
            st.code(text[:50_000], language="json")

            if len(text) > 50_000:
                st.caption("Metadata preview truncated.")

    elif artifact.kind == "jsonl":
        from Dashboards.research.watcher import watcher_analyses

        render_analyses(
            watcher_analyses(read_bytes(root, artifact.path), Path(artifact.path).name),
            artifact.path,
        )

    elif artifact.kind == "sqlite":
        records, truncated = read_fitness(root, artifact.path)
        if truncated:
            st.warning("Fitness cache display is limited to 50,000 rows.")
        frame = pd.DataFrame(records)
        render_analyses(analyze(artifact.producer, frame), artifact.path)
        interactive_table(
            frame,
            key=f"fitness-cache:{artifact.path}",
            scope="Loaded fitness cache records; may be a bounded preview",
        )

    elif artifact.kind == "image":
        st.image(
            verified_content
            if verified_content is not None
            else read_bytes(root, artifact.path)
        )

    elif artifact.kind == "unrecognized_csv":
        st.warning(
            "Unrecognized Stacking CSV schema; scientific analytics withheld. Inspect producer schema before use."
        )
    else:
        st.info("Raw dataset contents are intentionally not loaded.")


def definitions() -> None:
    """Explain metric semantics and interpretation boundaries."""
    interactive_table(
        pd.DataFrame(
            [
                {"metric": name, "definition": definition}
                for name, definition in METRIC_NOTES.items()
            ]
        ),
        key="metric-definitions",
        scope="Metric definitions",
    )

    st.warning(
        "Scores produced by different evaluation protocols must not "
        "be assumed directly comparable. Observational summaries do "
        "not establish causal effects or statistical significance."
    )
