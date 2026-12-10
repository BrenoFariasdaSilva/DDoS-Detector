"""Read-only methodology comparisons over one explicitly selected result source."""

from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from Dashboards.analytics import export_csv
from Dashboards.research import methodology_analysis as analysis
from Dashboards.research.methodology_export import four_table_zip
from Dashboards.research.methodology_source import load_source_with_audit, source_options
from Dashboards.research.exports import figure_bytes
from Dashboards.table_view import interactive_table
from Dashboards.theme import plotly_chart
from utils.stacking.statistics_analysis import DIRECTIONS, METRICS

level = analysis.level


def _frame(rows):
    frame = pd.DataFrame(rows) if rows else pd.DataFrame()
    for column in frame:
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


def _paired_chart(pairs, metric, dimension, baseline, rows, evidence):
    """Render one requested view from exact paired observations."""
    choices = [
        "Sorted paired delta",
        "Baseline vs candidate",
        "Paired delta distribution",
        "Classifier by feature heatmap",
    ]
    if dimension == "Augmentation" and baseline == "Original":
        choices.append("Augmentation dose response")
    chart_type = st.selectbox("Paired chart", choices, key="method-chart-type")
    source_pairs = pairs
    if chart_type == "Augmentation dose response":
        source_pairs = []
        ratios = sorted(
            {level(row, "Augmentation") for row in rows if level(row, "Augmentation") != "Original"},
            key=lambda item: float(item.removeprefix("Augmented ")),
        )
        for ratio in ratios:
            try:
                found = analysis.analyze_pairs(rows, "Augmentation", "Original", ratio)["pairs"]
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
            interactive_table(cells, key="method-heatmap-cells", scope="Observed matched pairs per cell")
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
    plotly_chart(figure, width="stretch", key="method-paired-chart")
    with st.expander("Publication figure export"):
        format_name = st.selectbox("Figure format", ("png", "svg", "pdf"), key="method-figure-format")
        if st.button("Prepare figure", key="method-prepare-figure"):
            try:
                rendered = figure_bytes(figure, format_name)
            except (ValueError, RuntimeError, OSError, ImportError) as error:
                st.warning(f"Static figure unavailable: {error}")
            else:
                st.download_button("Download figure", rendered, f"methodology-pairs.{format_name}", on_click="ignore")


def methodology_page(root: Path, artifacts) -> None:
    """Choose one source and cohort, then render only the requested analysis."""
    st.header("Methodology Comparison")
    st.caption("Observed results only. Matched configuration differences are descriptive, not causal estimates.")
    if st.button("Reset methodology controls", key="method-reset"):
        for name in list(st.session_state):
            if isinstance(name, str) and name.startswith("method-") and name != "method-reset":
                del st.session_state[name]
        st.rerun()
    options = source_options(artifacts)
    if not options:
        st.info("No supported Stacking observation reports or active cache results in this dataset scope.")
        return
    choice = st.selectbox("Result source", options, format_func=lambda option: option[0], key="method-source")
    if st.button("Refresh methodology source"):
        st.rerun()
    try:
        source = load_source_with_audit(root, choice[1])
        rows = source["rows"]
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Source cannot be analyzed as a complete snapshot: {error}")
        return
    source_audit = source["audit"]
    exclusions = [entry for entry in source_audit if entry.get("severity") != "warning"]
    if source_audit:
        st.warning(
            f"Source audit: {len(exclusions)} excluded records and "
            f"{len(source_audit) - len(exclusions)} warnings. Inspect Coverage and audit."
        )
    if not rows:
        st.info("No completed canonical observations in this source.")
        if source_audit:
            interactive_table(_frame(source_audit), key=f"method:empty-source-audit:{choice[1]}")
        return
    member = next((item for item in artifacts if item.path == choice[1]), None)
    modified = (
        datetime.fromtimestamp(member.modified_ns / 1e9, timezone.utc).isoformat() if member is not None else "unknown"
    )
    verification = "verified manifest" if choice[2] == "export" else "stable cache snapshot at load"
    st.caption(
        f"{verification} · {choice[1]} · {len(rows):,} completed observations · "
        f"selected catalog member modified {modified}"
    )
    runs = sorted({row["experiment_run"] for row in rows})
    selected_runs = st.multiselect("Runs", runs, default=[1] if 1 in runs else runs[:1], key=f"method-runs:{choice[1]}")
    if not selected_runs:
        st.info("Select at least one run.")
        return
    rows = [row for row in rows if row["experiment_run"] in selected_runs]
    with st.expander("Cohort filters · evaluation, classifier, features, optimization", expanded=False):
        for field, label in (
            ("dataset", "Dataset"),
            ("execution_mode", "Execution mode"),
            ("cv_method", "Evaluation protocol"),
            ("attack_types_combined", "Attack scope"),
            ("classifier_type", "Classifier type"),
            ("model_name", "Model"),
            ("feature_set", "Feature selection"),
            ("hyperparameter_mode", "Hyperparameters"),
            ("device", "Device"),
            ("Hardware", "Hardware and OS"),
        ):
            values = sorted({str(row.get(field)) for row in rows if row.get(field) not in (None, "")})
            if len(values) > 1:
                default = (
                    values[:1]
                    if field in {"dataset", "execution_mode", "cv_method", "attack_types_combined"}
                    else values
                )
                chosen = st.multiselect(label, values, default=default, key=f"method-filter:{choice[1]}:{field}")
                rows = [row for row in rows if str(row.get(field)) in chosen]
    st.caption(
        f"Selected cohort: {len(rows):,} observations across {len(set(row['experiment_run'] for row in rows))} runs"
    )
    if not rows:
        st.info("No observations match the selected filters.")
        return
    metrics = [name for name in METRICS if any(name in row for row in rows)]
    if not metrics:
        st.warning("No supported metric columns in these observations.")
        return
    metric = st.selectbox("Metric", metrics, format_func=_metric_label, key="method-metric")
    dimension = st.selectbox(
        "Contrast factor",
        ("Augmentation", "Hyperparameters", "Feature_Selection", "Classifiers"),
        key="method-dimension",
    )
    levels = sorted({level(row, dimension) for row in rows if level(row, dimension)})
    if dimension == "Augmentation":
        levels.sort(key=lambda item: -1 if item == "Original" else float(item.removeprefix("Augmented ")))
    if len(levels) < 2:
        st.info("This cohort has fewer than two observed factor levels. Rankings remain available.")
    baseline = st.selectbox("Baseline", levels, key=f"method-baseline:{dimension}") if levels else None
    candidates = [value for value in levels if value != baseline]
    candidate = st.selectbox("Candidate", candidates, key=f"method-candidate:{dimension}") if candidates else None
    weight = st.slider("Combined score: weighted F1 share", 0.0, 1.0, 0.5, 0.05, key="method-weight")
    try:
        result = (
            analysis.analyze_pairs(rows, dimension, baseline, candidate)
            if baseline is not None and candidate is not None
            else {"pairs": [], "audit": []}
        )
    except ValueError as error:
        st.warning(str(error))
        result = {"pairs": [], "audit": [{"reason": str(error)}]}
    pairs = result["pairs"]
    quality_counts = {
        quality: sum(pair["quality"] == quality for pair in pairs) for quality in ("strict", "historical", "confounded")
    }
    st.caption(
        "Matching evidence: "
        + ", ".join(f"{name} {count}" for name, count in quality_counts.items())
        + f"; unmatched or invalid contexts {len(result['audit'])}."
    )
    evidence = st.selectbox(
        "Comparison evidence",
        ("Strict only", "Strict and historical", "All for audit"),
        index=1,
        key="method-evidence",
        help="Historical matches lack complete verification metadata; confounded pairs are exploratory.",
    )
    if evidence == "Strict only":
        pairs = [pair for pair in pairs if pair["quality"] == "strict"]
    elif evidence == "Strict and historical":
        pairs = [pair for pair in pairs if pair["quality"] != "confounded"]
    ranked = analysis.rankings(rows, weight=weight)
    best_f1 = max(ranked["f1"], key=lambda row: float(row["weighted_f1_score"]), default=None)
    summary_columns = st.columns(4)
    summary_columns[0].metric("Observed configurations", len(rows))
    summary_columns[1].metric("Selected runs", len(set(row["experiment_run"] for row in rows)))
    summary_columns[2].metric("Matched pairs shown", len(pairs))
    summary_columns[3].metric(
        "Best observed weighted F1", f"{float(best_f1['weighted_f1_score']):.6f}" if best_f1 else "N/A"
    )
    if best_f1:
        st.caption(
            "Best F1 observation: "
            + " · ".join(
                str(best_f1.get(name, "unknown"))
                for name in ("model_name", "feature_set", "hyperparameter_mode", "augmentation_ratio", "experiment_run")
            )
            + ". This is an observed score within the selected scope, not an estimated effect."
        )
    tables = {
        "matched_comparison": _frame(pairs),
        "best_f1": _frame(ranked["f1"]),
        "best_accuracy": _frame(ranked["accuracy"]),
        "best_combined": _frame(ranked["combined"]),
    }
    with st.expander("Download complete four-table analysis"):
        if st.button("Prepare four tables", key="method-prepare-tables"):
            try:
                bundle = four_table_zip(
                    tables,
                    source=choice[1],
                    source_kind=choice[2],
                    scope={
                        "runs": selected_runs,
                        "dimension": dimension,
                        "baseline": baseline,
                        "candidate": candidate,
                        "metric": metric,
                        "evidence": evidence,
                    },
                    weight=weight,
                    verification="verified_manifest" if choice[2] == "export" else "stable_cache_snapshot",
                )
            except ValueError as error:
                st.warning(str(error))
            else:
                st.download_button(
                    "Download four tables (ZIP)",
                    bundle,
                    "methodology-comparison.zip",
                    "application/zip",
                    on_click="ignore",
                )
    st.metric("Displayed matched pairs", len(pairs))
    summary = analysis.paired_summary(pairs, metric)
    st.caption(
        f"Paired {metric}: n={summary['n']}, mean={summary['mean']}, median={summary['median']}, "
        f"improved={summary['improved']}, unchanged={summary['unchanged']}, worsened={summary['worsened']}. "
        "Each pair is one configuration in one run; no inferential claim is made."
    )
    view = st.selectbox(
        "Analysis view",
        (
            "Matched comparison",
            "Best weighted F1",
            "Best accuracy",
            "Best combined",
            "Augmentation triples",
            "Interactions",
            "Joint configuration",
            "One-factor alternatives",
            "Aggregate rankings",
            "Repeated runs and statistics",
            "Performance trade-offs",
            "Coverage and audit",
        ),
        key="method-view",
    )
    if view in ("Matched comparison", "Best weighted F1", "Best accuracy", "Best combined"):
        key = {
            "Matched comparison": "matched_comparison",
            "Best weighted F1": "best_f1",
            "Best accuracy": "best_accuracy",
            "Best combined": "best_combined",
        }[view]
        frame = tables[key]
        if frame.empty:
            st.info("No eligible observations for this view.")
            return
        if key != "matched_comparison":
            st.caption(
                "Scores and rank numbers are ordered within each rank_scope cohort; compare ranks only within a cohort."
            )
            top_n = st.selectbox("Display top observations", ("All", 10, 25, 50, 100), key=f"method-top:{key}")
            displayed = frame if top_n == "All" else frame.groupby("rank_scope", sort=False).head(top_n)
        else:
            displayed = frame
        interactive_table(
            displayed,
            key=f"method:{key}:{choice[1]}",
            scope=f"Displaying {len(displayed):,} of {len(frame):,} analytical rows; CSV is complete",
        )
        st.download_button("Download complete table (CSV)", _csv(frame), f"{key}.csv", "text/csv")
        if key == "matched_comparison":
            _paired_chart(pairs, metric, dimension, baseline, rows, evidence)
    elif view == "Augmentation triples":
        ratios = sorted(
            {level(row, "Augmentation") for row in rows if level(row, "Augmentation")},
            key=lambda item: -1 if item == "Original" else float(item.removeprefix("Augmented ")),
        )
        chosen = st.multiselect(
            "Observed ratios", ratios, default=ratios[:3], max_selections=3, key="method-triple-ratios"
        )
        frame = (
            _frame(analysis.ratio_triples(rows, (chosen[0], chosen[1], chosen[2])))
            if len(chosen) == 3
            else pd.DataFrame()
        )
        audit = analysis.ratio_triple_audit(rows, (chosen[0], chosen[1], chosen[2])) if len(chosen) == 3 else []
        st.caption(f"Complete triples: {len(frame)}; incomplete, ambiguous, or confounded contexts: {len(audit)}.")
        if frame.empty:
            st.info("No complete same-run triple for these levels.")
        else:
            interactive_table(frame, key=f"method:triples:{choice[1]}")
            st.download_button("Download triples (CSV)", _csv(frame), "augmentation-triples.csv", "text/csv")
        if audit:
            with st.expander("Triple coverage audit"):
                interactive_table(_frame(audit), key=f"method:triple-audit:{choice[1]}")
    elif view == "Interactions":
        st.info("Choose two factors and complete observed levels to inspect four-cell interactions.")
        factors = ("Augmentation", "Hyperparameters", "Feature_Selection")
        first = st.selectbox("Factor A", factors, key="method-factor-a")
        second = st.selectbox("Factor B", [factor for factor in factors if factor != first], key="method-factor-b")
        a_levels = sorted({level(row, first) for row in rows})
        b_levels = sorted({level(row, second) for row in rows})
        a = st.multiselect(
            "Two A levels", a_levels, default=a_levels[:2], max_selections=2, key="method-factor-a-levels"
        )
        b = st.multiselect(
            "Two B levels", b_levels, default=b_levels[:2], max_selections=2, key="method-factor-b-levels"
        )
        if len(a) == len(b) == 2:
            frame = _frame(analysis.interactions(rows, (first, second), ((a[0], a[1]), (b[0], b[1])), metric))
            if frame.empty:
                st.warning("No complete compatible 2×2 block; an absent cell is not a zero interaction.")
            else:
                interactive_table(frame, key=f"method:interactions:{choice[1]}")
                st.download_button("Download interactions (CSV)", _csv(frame), "interactions.csv", "text/csv")
    elif view in {"Joint configuration", "One-factor alternatives"}:
        identities = sorted({row["cache_identity"] for row in rows})
        labels = {
            row["cache_identity"]: (
                f"{row.get('model_name')} · {row.get('feature_set')} · "
                f"{row.get('hyperparameter_mode')} · {row.get('augmentation_ratio')}"
            )
            for row in rows
        }
        reference = st.selectbox(
            "Reference configuration", identities, format_func=lambda item: labels[item], key="method-reference"
        )
        if view == "Joint configuration":
            remaining = [item for item in identities if item != reference]
            if not remaining:
                st.info("Choose a cohort with at least two observed configurations.")
                return
            candidate_identity = st.selectbox(
                "Candidate configuration",
                remaining,
                format_func=lambda item: labels[item],
                key="method-joint-candidate",
            )
            comparison = analysis.joint_configuration_pairs(rows, reference, candidate_identity)
        else:
            comparison = analysis.one_factor_removals(rows, reference)
            st.caption(
                "Reference → observed alternative. Inspect changed factors and levels to determine addition or removal."
            )
        frame = _frame(comparison["pairs"])
        st.caption(f"Observed same-run comparisons: {len(frame)}; missing or excluded: {len(comparison['audit'])}.")
        if frame.empty:
            st.info("No matching observed counterpart for this configuration.")
        else:
            interactive_table(frame, key=f"method:{view}:{choice[1]}")
            st.download_button("Download comparisons (CSV)", _csv(frame), "configuration-comparison.csv", "text/csv")
    elif view == "Aggregate rankings":
        common = st.checkbox("Require common observed runs", value=True, key="method-common-runs")
        aggregate = analysis.aggregate_rankings(rows, weight=weight, common_runs=common)
        name = st.selectbox("Aggregate metric", ("f1", "accuracy", "combined"), key="method-aggregate-metric")
        frame = _frame(aggregate[name])
        st.caption(
            "Ranks are local to each recorded evaluation and environment cohort. Configuration means over observed"
            " runs; inference requires independent replication evidence."
        )
        if frame.empty:
            st.info("No configurations with the required run coverage and metric.")
        else:
            interactive_table(frame, key=f"method:aggregate:{name}:{choice[1]}")
            st.download_button("Download aggregate rankings (CSV)", _csv(frame), "aggregate-rankings.csv", "text/csv")
    elif view == "Repeated runs and statistics":
        frame = _frame(analysis.paired_configuration_summaries(pairs, metric, tuple(selected_runs)))
        st.caption(
            "One row per configuration contrast; one paired delta per valid run. SD requires at least two runs. "
            "Intervals and hypothesis tests are withheld without independent replication evidence."
        )
        if frame.empty:
            st.info("No metric-valid paired runs in this cohort and evidence view.")
        else:
            interactive_table(frame, key=f"method:repeated:{choice[1]}")
            st.download_button("Download repeated-run summaries (CSV)", _csv(frame), "paired-runs.csv", "text/csv")
    elif view == "Performance trade-offs":
        quality_metrics = [name for name in metrics if DIRECTIONS[name] == "higher"]
        cost_metrics = [name for name in metrics if DIRECTIONS[name] == "lower"]
        if not quality_metrics or not cost_metrics:
            st.info("This source has no complete quality and runtime metric pair.")
            return
        quality = st.selectbox(
            "Quality objective (maximize)", quality_metrics, format_func=_metric_label, key="method-quality-objective"
        )
        cost = st.selectbox(
            "Runtime objective (minimize)", cost_metrics, format_func=_metric_label, key="method-cost-objective"
        )
        frame = _frame(analysis.pareto_tradeoff(rows, quality, cost))
        st.caption(
            "Complete cases only. Pareto flags are computed within the same run, evaluation context, and "
            "recorded environment; equal points remain nondominated. Runtime is not a speedup claim."
        )
        if frame.empty:
            st.info("No observations have both selected metrics in the same valid scope.")
        else:
            interactive_table(frame, key=f"method:pareto:{choice[1]}")
            st.download_button("Download trade-offs (CSV)", _csv(frame), "performance-tradeoffs.csv", "text/csv")
            plotly_chart(
                px.scatter(
                    frame.head(500),
                    x="cost",
                    y="quality",
                    color="pareto_optimal",
                    hover_data=["identity", "run"],
                    labels={"cost": _metric_label(cost), "quality": _metric_label(quality)},
                ),
                width="stretch",
                key="method-pareto-chart",
            )
            if len(frame) > 500:
                st.caption(f"Chart shows 500 of {len(frame):,} deterministic points; table and export are complete.")
        feature_frame = _frame(analysis.feature_count_tradeoff(rows, quality))
        if not feature_frame.empty:
            st.subheader("Feature count versus performance")
            interactive_table(feature_frame, key=f"method:feature-count:{choice[1]}")
            plotly_chart(
                px.scatter(
                    feature_frame.head(500),
                    x="feature_count",
                    y="score",
                    color="feature_count_kind",
                    hover_data=["identity", "experiment_run"],
                ),
                width="stretch",
                key="method-feature-count-chart",
            )
    else:
        st.caption("Available completed observations; absent tasks are not inferred without a verified plan.")
        st.metric("Source exclusions and matching decisions", len(source_audit) + len(result["audit"]))
        if source_audit:
            st.subheader("Source audit")
            interactive_table(_frame(source_audit), key=f"method:source-audit:{choice[1]}")
        if result["audit"]:
            st.subheader("Matching audit")
            interactive_table(_frame(result["audit"]), key=f"method:matching-audit:{choice[1]}")
        if not source_audit and not result["audit"]:
            interactive_table(_frame(rows), key=f"method:observations:{choice[1]}")
