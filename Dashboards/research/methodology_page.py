"""Read-only methodology comparisons over one explicitly selected result source."""

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st

from Dashboards.research import methodology_analysis as analysis
from Dashboards.research.methodology_export import four_table_zip
from Dashboards.research.methodology_coverage import compatible_plan_paths, load_plan_reconciliation
from Dashboards.research.methodology_discrepancy import load_discrepancy, same_results_root
from Dashboards.research.methodology_source import load_source_with_audit, source_options
from Dashboards.research.contracts import Analysis
from Dashboards.research.exports import latex_table, publication_bundle
from Dashboards.table_view import interactive_table
from Dashboards.theme import plotly_chart
from utils.stacking.statistics_analysis import DIRECTIONS, METRICS

from Dashboards.research.methodology_display import (
    _frame,
    _csv,
    _metric_label,
    _paired_chart,
    _absolute_heatmap,
    _widget_key,
)

level = analysis.level


def _publication_controls(frame, name, context):
    """Prepare complete CSV/LaTeX publication outputs only on request."""
    with st.expander("Publication table outputs"):
        if st.button("Prepare LaTeX", key=_widget_key(f"method-latex:{name}")):
            st.download_button(
                "Download escaped LaTeX table",
                latex_table(frame),
                f"{name}.tex",
                "text/plain",
                key=_widget_key(f"method-latex-download:{name}"),
                on_click="ignore",
            )
        if st.button("Prepare publication bundle", key=_widget_key(f"method-publication:{name}")):
            try:
                publication = publication_bundle(
                    Analysis(name.replace("_", " ").title(), frame, note="Complete observed methodology table"),
                    context,
                )
            except (ValueError, RuntimeError, OSError, ImportError) as error:
                st.warning(f"Publication bundle unavailable: {error}")
            else:
                st.download_button(
                    "Download publication bundle (ZIP)",
                    publication,
                    f"{name}-publication.zip",
                    "application/zip",
                    key=_widget_key(f"method-publication-download:{name}"),
                    on_click="ignore",
                )


def methodology_page(root: Path, artifacts) -> None:
    """Choose one source and cohort, then render only the requested analysis."""
    st.header("Methodology Comparison")
    st.caption("Observed results only. Matched configuration differences are descriptive, not causal estimates.")
    if st.button("Reset methodology controls", key="method-reset"):
        generation = st.session_state.get("method-reset-generation", 0) + 1
        for name in list(st.session_state):
            if isinstance(name, str) and name.startswith(("method-", "method:")) and name != "method-reset":
                del st.session_state[name]
        st.session_state["method-reset-generation"] = generation
        st.rerun()
    options = source_options(artifacts)
    if not options:
        st.info("No supported Stacking observation reports or active cache results in this dataset scope.")
        return
    choice = st.selectbox(
        "Result source", options, format_func=lambda option: option[0], key=_widget_key("method-source")
    )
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
        plans = compatible_plan_paths(artifacts, choice[1])
        if plans:
            plan_path = st.selectbox(
                "Persisted producer plan", plans, key=_widget_key(f"method-empty-plan:{choice[1]}")
            )
            try:
                empty_coverage = load_plan_reconciliation(root, plan_path, choice[1], [])
            except (OSError, ValueError, KeyError) as error:
                st.warning(f"Plan cannot establish expected coverage: {error}")
            else:
                st.metric(
                    "Eligible planned tasks with observed weighted F1",
                    f"0 / {empty_coverage['eligible']:,}",
                )
                st.caption(
                    "All expected tasks come from the stable persisted producer plan; no completed canonical"
                    " observations were found."
                )
                frame = _frame(empty_coverage["rows"])
                interactive_table(frame, key=_widget_key(f"method:empty-plan:{choice[1]}"))
                st.download_button(
                    "Download complete plan reconciliation (CSV)", _csv(frame), "plan-reconciliation.csv", "text/csv"
                )
                _publication_controls(
                    frame,
                    "empty_plan_reconciliation",
                    {
                        "source": choice[1],
                        "source_digests": source["source_digests"],
                        "plan": plan_path,
                        "plan_sha256": empty_coverage["plan_sha256"],
                        "eligible": empty_coverage["eligible"],
                        "observed": 0,
                    },
                )
        if source_audit:
            interactive_table(_frame(source_audit), key=_widget_key(f"method:empty-source-audit:{choice[1]}"))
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
    selected_runs = st.multiselect(
        "Runs", runs, default=[1] if 1 in runs else runs[:1], key=_widget_key(f"method-runs:{choice[1]}")
    )
    if not selected_runs:
        st.info("Select at least one run.")
        return
    rows = [row for row in rows if row["experiment_run"] in selected_runs]
    selected_filters = {}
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
                chosen = st.multiselect(
                    label, values, default=default, key=_widget_key(f"method-filter:{choice[1]}:{field}")
                )
                selected_filters[field] = (set(chosen), set(values))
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
    metric = st.selectbox("Metric", metrics, format_func=_metric_label, key=_widget_key("method-metric"))
    dimension = st.selectbox(
        "Contrast factor",
        ("Augmentation", "Hyperparameters", "Feature_Selection", "Classifiers"),
        key=_widget_key("method-dimension"),
    )
    levels = sorted({level(row, dimension) for row in rows if level(row, dimension)})
    if dimension == "Augmentation":
        levels.sort(key=lambda item: -1 if item == "Original" else float(item.removeprefix("Augmented ")))
    if len(levels) < 2:
        st.info("This cohort has fewer than two observed factor levels. Rankings remain available.")
    baseline = st.selectbox("Baseline", levels, key=_widget_key(f"method-baseline:{dimension}")) if levels else None
    candidates = [value for value in levels if value != baseline]
    candidate = (
        st.selectbox("Candidate", candidates, key=_widget_key(f"method-candidate:{dimension}")) if candidates else None
    )
    weight = st.slider("Combined score: weighted F1 share", 0.0, 1.0, 0.5, 0.05, key=_widget_key("method-weight"))
    try:
        result = (
            analysis.analyze_pairs(rows, dimension, baseline, candidate, weight=weight)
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
        key=_widget_key("method-evidence"),
        help="Historical matches lack complete verification metadata; confounded pairs are exploratory.",
    )
    if evidence == "Strict only":
        pairs = [pair for pair in pairs if pair["quality"] == "strict"]
    elif evidence == "Strict and historical":
        pairs = [pair for pair in pairs if pair["quality"] != "confounded"]
    tolerance = st.number_input(
        "Practical equality tolerance (metric units)",
        min_value=0.0,
        value=0.0,
        step=0.0001,
        format="%.6f",
        key=_widget_key("method-equality-tolerance"),
    )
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
        if st.button("Prepare four tables", key=_widget_key("method-prepare-tables")):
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
                        "filters": {name: sorted(chosen) for name, (chosen, _) in selected_filters.items()},
                        "equality_tolerance": tolerance,
                        "source_exclusions": len(exclusions),
                        "matching_audit_rows": len(result["audit"]),
                        "aggregation": "one observed configuration per run; pair deltas are candidate minus baseline",
                    },
                    weight=weight,
                    verification="verified_manifest" if choice[2] == "export" else "stable_cache_snapshot",
                    source_digests=source["source_digests"],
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
    summary = analysis.paired_summary(pairs, metric, tolerance=tolerance)
    if summary["n"]:
        st.caption(
            f"Paired {metric}: n={summary['n']}, mean={summary['mean']}, median={summary['median']}, "
            f"sample SD={summary['sample_sd'] if summary['sample_sd'] is not None else 'N/A (one pair)'}, "
            f"improved={summary['improved']}, unchanged={summary['unchanged']}, "
            f"worsened={summary['worsened']} at ±{tolerance:g} tolerance. "
            "Each pair is one configuration in one run; no inferential claim is made."
        )
        categories = analysis.paired_f1_accuracy_categories(pairs, tolerance=tolerance)
        st.caption(
            "Pairs with both weighted F1 and accuracy: "
            + ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in categories.items())
            + ". Missing metric pairs are outside the five both-metric categories."
        )
        if summary["n"] >= 5:
            with st.expander("Sensitivity to extreme paired changes"):
                trim = st.slider(
                    "Symmetric tail trim (fraction per tail)", 0.0, 0.20, 0.0, 0.05, key=_widget_key("method-trim")
                )
                sensitivity = analysis.paired_trimmed_sensitivity(pairs, metric, trim)
                st.caption(
                    f"Original untrimmed mean Δ {summary['mean']} from {summary['n']} valid pairs. "
                    f"Sensitivity only: trim {sensitivity['trim_each_tail']} from each tail; "
                    f"mean Δ {sensitivity['trimmed_mean_delta']} from {sensitivity['retained_pairs']} retained pairs. "
                    "All original rows remain in tables and exports."
                )
    else:
        st.info(
            f"No metric-valid pairs in {evidence.lower()} for this contrast. "
            f"The audit still contains {quality_counts['confounded']:,} confounded candidates; "
            "select All for audit to inspect them without treating them as controlled comparisons."
        )
    publication_context = {
        "source": choice[1],
        "source_kind": choice[2],
        "source_digests": source["source_digests"],
        "runs": selected_runs,
        "filters": {name: sorted(chosen) for name, (chosen, _) in selected_filters.items()},
        "dimension": dimension,
        "baseline": baseline,
        "candidate": candidate,
        "metric": metric,
        "evidence": evidence,
        "equality_tolerance": tolerance,
        "combined_f1_weight": weight,
        "source_exclusions": len(exclusions),
        "matching_audit_rows": len(result["audit"]),
        "aggregation": "one observed configuration per run; candidate minus baseline",
    }
    view = st.selectbox(
        "Analysis view",
        (
            "Overview",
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
            "Absolute heatmap",
            "Coverage and audit",
            "Source discrepancy",
        ),
        key=_widget_key("method-view"),
    )
    if view == "Overview":
        st.subheader("Observed methodology scope")
        st.caption(
            f"{len(rows):,} completed observations · {len(set(row['cache_identity'] for row in rows)):,} "
            f"distinct configurations · {len(set(row['experiment_run'] for row in rows)):,} runs · "
            f"{len(result['audit']):,} unmatched or invalid contexts. "
            "A configuration can appear in more than one run."
        )
        st.write(
            {
                "observed_ratios": sorted(
                    {
                        str(row.get("augmentation_ratio"))
                        for row in rows
                        if row.get("augmentation_ratio") not in (None, "")
                    }
                ),
                "classifiers": sorted({str(row.get("model_name")) for row in rows if row.get("model_name")}),
                "feature_methods": sorted({str(row.get("feature_set")) for row in rows if row.get("feature_set")}),
                "matching_quality_all_candidates": quality_counts,
            }
        )
        for label, key, score_name in (
            ("Best observed weighted F1", "f1", "weighted_f1_score"),
            ("Best observed accuracy", "accuracy", "accuracy"),
            ("Best observed derived combined score", "combined", "combined_score"),
        ):
            best = max(ranked[key], key=lambda row: float(row[score_name]), default=None)
            if best is None:
                st.info(f"{label}: no valid observation in this scope.")
            else:
                st.metric(label, f"{float(best[score_name]):.6f}")
                st.caption(
                    " · ".join(
                        str(best.get(name, "unknown"))
                        for name in (
                            "model_name",
                            "feature_set",
                            "hyperparameter_mode",
                            "augmentation_ratio",
                            "experiment_run",
                        )
                    )
                    + ". Scores are from one observed run, not combined across configurations."
                )
        if summary["n"]:
            cost_summary = analysis.paired_summary(pairs, "elapsed_time_s", tolerance=tolerance)
            st.caption(
                f"Selected contrast: {summary['n']:,} metric-valid pairs; mean Δ {metric} "
                f"{summary['mean']}, median Δ {summary['median']}; "
                f"elapsed-time pairs {cost_summary['n']:,}, mean candidate−baseline seconds {cost_summary['mean']}. "
                "These are descriptive within-run differences."
            )
    elif view in ("Matched comparison", "Best weighted F1", "Best accuracy", "Best combined"):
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
            top_n = st.selectbox(
                "Display top observations", ("All", 10, 25, 50, 100), key=_widget_key(f"method-top:{key}")
            )
            displayed = frame if top_n == "All" else frame.groupby("rank_scope", sort=False).head(top_n)
        else:
            displayed = frame
        interactive_table(
            displayed,
            key=_widget_key(f"method:{key}:{choice[1]}"),
            scope=f"Displaying {len(displayed):,} of {len(frame):,} analytical rows; CSV is complete",
        )
        st.download_button("Download complete table (CSV)", _csv(frame), f"{key}.csv", "text/csv")
        _publication_controls(frame, key, publication_context)
        if key == "matched_comparison":
            _paired_chart(pairs, metric, dimension, baseline, rows, evidence, weight)
    elif view == "Augmentation triples":
        ratios = sorted(
            {level(row, "Augmentation") for row in rows if level(row, "Augmentation")},
            key=lambda item: -1 if item == "Original" else float(item.removeprefix("Augmented ")),
        )
        chosen = st.multiselect(
            "Observed ratios", ratios, default=ratios[:3], max_selections=3, key=_widget_key("method-triple-ratios")
        )
        frame = (
            _frame(analysis.ratio_triples(rows, (chosen[0], chosen[1], chosen[2]), weight=weight))
            if len(chosen) == 3
            else pd.DataFrame()
        )
        audit = analysis.ratio_triple_audit(rows, (chosen[0], chosen[1], chosen[2])) if len(chosen) == 3 else []
        st.caption(f"Complete triples: {len(frame)}; incomplete, ambiguous, or confounded contexts: {len(audit)}.")
        if frame.empty:
            st.info("No complete same-run triple for these levels.")
        else:
            interactive_table(frame, key=_widget_key(f"method:triples:{choice[1]}"))
            st.download_button("Download triples (CSV)", _csv(frame), "augmentation-triples.csv", "text/csv")
            _publication_controls(frame, "augmentation_triples", publication_context)
        if audit:
            with st.expander("Triple coverage audit"):
                interactive_table(_frame(audit), key=_widget_key(f"method:triple-audit:{choice[1]}"))
    elif view == "Interactions":
        st.info("Choose two factors and complete observed levels to inspect four-cell interactions.")
        factors = ("Augmentation", "Hyperparameters", "Feature_Selection")
        first = st.selectbox("Factor A", factors, key=_widget_key("method-factor-a"))
        second = st.selectbox(
            "Factor B", [factor for factor in factors if factor != first], key=_widget_key("method-factor-b")
        )
        a_levels = sorted({level(row, first) for row in rows})
        b_levels = sorted({level(row, second) for row in rows})
        a = st.multiselect(
            "Two A levels", a_levels, default=a_levels[:2], max_selections=2, key=_widget_key("method-factor-a-levels")
        )
        b = st.multiselect(
            "Two B levels", b_levels, default=b_levels[:2], max_selections=2, key=_widget_key("method-factor-b-levels")
        )
        if len(a) == len(b) == 2:
            matrix = _frame(analysis.interaction_matrix(rows, (first, second), ((a[0], a[1]), (b[0], b[1])), metric))
            st.caption(
                "Each row is one cell of a user-selected 2×2 block within one run and locked context. Missing cells are"
                " unavailable, not zero or planned tasks."
            )
            if not matrix.empty:
                interactive_table(matrix, key=_widget_key(f"method:interaction-matrix:{choice[1]}"))
                st.download_button(
                    "Download interaction matrix (CSV)", _csv(matrix), "interaction-matrix.csv", "text/csv"
                )
                _publication_controls(matrix, "interaction_matrix", publication_context)
            frame = _frame(analysis.interactions(rows, (first, second), ((a[0], a[1]), (b[0], b[1])), metric))
            if frame.empty:
                st.warning("No complete compatible 2×2 block; an absent cell is not a zero interaction.")
            else:
                interactive_table(frame, key=_widget_key(f"method:interactions:{choice[1]}"))
                st.download_button("Download interactions (CSV)", _csv(frame), "interactions.csv", "text/csv")
                _publication_controls(frame, "interactions", publication_context)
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
            "Reference configuration",
            identities,
            format_func=lambda item: labels[item],
            key=_widget_key("method-reference"),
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
                key=_widget_key("method-joint-candidate"),
            )
            comparison = analysis.joint_configuration_pairs(rows, reference, candidate_identity, weight=weight)
        else:
            comparison = analysis.one_factor_removals(rows, reference, weight=weight)
            st.caption(
                "Reference → observed alternative. Inspect changed factors and levels to determine addition or removal."
            )
        frame = _frame(comparison["pairs"])
        st.caption(f"Observed same-run comparisons: {len(frame)}; missing or excluded: {len(comparison['audit'])}.")
        if frame.empty:
            st.info("No matching observed counterpart for this configuration.")
        else:
            interactive_table(frame, key=_widget_key(f"method:{view}:{choice[1]}"))
            st.download_button("Download comparisons (CSV)", _csv(frame), "configuration-comparison.csv", "text/csv")
            _publication_controls(frame, "configuration_comparison", publication_context)
    elif view == "Aggregate rankings":
        common = st.checkbox("Require common observed runs", value=True, key=_widget_key("method-common-runs"))
        aggregate = analysis.aggregate_rankings(rows, weight=weight, common_runs=common)
        name = st.selectbox(
            "Aggregate metric", ("f1", "accuracy", "combined"), key=_widget_key("method-aggregate-metric")
        )
        frame = _frame(aggregate[name])
        st.caption(
            "Ranks are local to each recorded evaluation and environment cohort. Configuration means over observed"
            " runs; inference requires independent replication evidence."
        )
        if frame.empty:
            st.info("No configurations with the required run coverage and metric.")
        else:
            interactive_table(frame, key=_widget_key(f"method:aggregate:{name}:{choice[1]}"))
            st.download_button("Download aggregate rankings (CSV)", _csv(frame), "aggregate-rankings.csv", "text/csv")
            _publication_controls(frame, "aggregate_rankings", publication_context)
    elif view == "Repeated runs and statistics":
        independent = st.checkbox(
            "I predeclared that distinct run splits and test cohorts are independent replication units",
            value=False,
            key=_widget_key("method-independent-runs"),
        )
        alpha = st.selectbox(
            "Predeclared significance threshold", (0.01, 0.05, 0.10), index=1, key=_widget_key("method-alpha")
        )
        summaries = analysis.paired_configuration_summaries(pairs, metric, tuple(selected_runs))
        frame = _frame(analysis.paired_run_inference(summaries, alpha=alpha, independent_runs=independent))
        st.caption(
            "One row per configuration contrast and one paired delta per valid run. SD requires two runs; "
            "paired t intervals and two-sided tests require at least three strict pairs, distinct recorded split and "
            "test identities, stable environment, nonzero variance and an explicit independence declaration. "
            "Holm correction covers all eligible contrasts in this displayed family; descriptive results are never "
            "promoted to inference."
        )
        if frame.empty:
            st.info("No metric-valid paired runs in this cohort and evidence view.")
        else:
            interactive_table(frame, key=_widget_key(f"method:repeated:{choice[1]}"))
            st.download_button("Download repeated-run summaries (CSV)", _csv(frame), "paired-runs.csv", "text/csv")
            _publication_controls(
                frame,
                "paired_runs",
                {
                    **publication_context,
                    "alpha": alpha,
                    "independent_runs_declared": independent,
                    "multiple_testing": "Holm across eligible contrasts",
                },
            )
            eligible = frame.dropna(subset=["ci_lower", "ci_upper"]).copy()
            if not eligible.empty:
                eligible["contrast"] = [f"Contrast {index}" for index in range(1, len(eligible) + 1)]
                eligible["upper_error"] = eligible["ci_upper"] - eligible["mean_delta"]
                eligible["lower_error"] = eligible["mean_delta"] - eligible["ci_lower"]
                figure = px.scatter(
                    eligible,
                    x="mean_delta",
                    y="contrast",
                    error_x="upper_error",
                    error_x_minus="lower_error",
                    hover_data=["baseline_cache_identity", "candidate_cache_identity", "n", "p_holm"],
                    labels={
                        "mean_delta": f"Paired mean candidate − baseline {_metric_label(metric)}",
                        "contrast": "Eligible contrast",
                    },
                )
                figure.add_vline(x=0, line_dash="dash", line_color="gray")
                plotly_chart(figure, width="stretch", key=_widget_key("method-repeated-forest"))
                st.caption(
                    "Intervals appear only for contrasts that passed all declared inference checks; labels map to the"
                    " complete table."
                )
    elif view == "Performance trade-offs":
        quality_metrics = [name for name in metrics if DIRECTIONS[name] == "higher"]
        cost_metrics = [name for name in metrics if DIRECTIONS[name] == "lower"]
        if not quality_metrics or not cost_metrics:
            st.info("This source has no complete quality and runtime metric pair.")
            return
        quality = st.selectbox(
            "Quality objective (maximize)",
            quality_metrics,
            format_func=_metric_label,
            key=_widget_key("method-quality-objective"),
        )
        cost = st.selectbox(
            "Runtime objective (minimize)",
            cost_metrics,
            format_func=_metric_label,
            key=_widget_key("method-cost-objective"),
        )
        frame = _frame(analysis.pareto_tradeoff(rows, quality, cost))
        st.caption(
            "Complete cases only. Pareto flags are computed within the same run, evaluation context, and "
            "recorded environment; equal points remain nondominated. Runtime is not a speedup claim."
        )
        if frame.empty:
            st.info("No observations have both selected metrics in the same valid scope.")
        else:
            interactive_table(frame, key=_widget_key(f"method:pareto:{choice[1]}"))
            st.download_button("Download trade-offs (CSV)", _csv(frame), "performance-tradeoffs.csv", "text/csv")
            _publication_controls(frame, "performance_tradeoffs", publication_context)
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
                key=_widget_key("method-pareto-chart"),
            )
            if len(frame) > 500:
                st.caption(f"Chart shows 500 of {len(frame):,} deterministic points; table and export are complete.")
        feature_frame = _frame(analysis.feature_count_tradeoff(rows, quality))
        if not feature_frame.empty:
            st.subheader("Feature count versus performance")
            interactive_table(feature_frame, key=_widget_key(f"method:feature-count:{choice[1]}"))
            plotly_chart(
                px.scatter(
                    feature_frame.head(500),
                    x="feature_count",
                    y="score",
                    color="feature_count_kind",
                    hover_data=["identity", "experiment_run"],
                ),
                width="stretch",
                key=_widget_key("method-feature-count-chart"),
            )
    elif view == "Absolute heatmap":
        _absolute_heatmap(rows, metric, selected_runs)
    elif view == "Source discrepancy":
        reports = [option[1] for option in options if option[2] == "export"]
        caches = [option[1] for option in options if option[2] == "cache"]
        if choice[2] == "export":
            reports = [choice[1]]
        else:
            caches = [choice[1]]
        pairs_of_sources = [
            (report, cache) for report in reports for cache in caches if same_results_root(report, cache)
        ]
        if not pairs_of_sources:
            st.info(
                "A verified observation report and active cache family from the same result root are required."
                " Discrepancy counts are unknown."
            )
            return
        report_path, cache_path = st.selectbox(
            "Report and cache family", pairs_of_sources, key=_widget_key(f"method-discrepancy-source:{choice[1]}")
        )
        try:
            discrepancy = load_discrepancy(root, report_path, cache_path)
        except (OSError, ValueError, KeyError) as error:
            st.warning(f"Exact source reconciliation unavailable: {error}")
            return
        st.caption(
            f"Family {discrepancy['family']} · verified report scope {discrepancy['export_scope_rows']} rows · "
            f"stable active cache scope {discrepancy['cache_scope_rows']} rows · "
            f"other report families {discrepancy['other_export_families']} rows. "
            "Each source is counted independently; cache-only rows can reflect a newer valid cache."
        )
        st.write(discrepancy["counts"])
        frame = _frame(discrepancy["rows"])
        interactive_table(frame, key=_widget_key(f"method:discrepancy:{choice[1]}"))
        st.download_button(
            "Download complete discrepancy table (CSV)", _csv(frame), "source-discrepancy.csv", "text/csv"
        )
        _publication_controls(
            frame,
            "source_discrepancy",
            {
                **publication_context,
                "report": report_path,
                "cache": cache_path,
                "export_scope_rows": discrepancy["export_scope_rows"],
                "cache_scope_rows": discrepancy["cache_scope_rows"],
                "discrepancy_counts": discrepancy["counts"],
            },
        )
        if discrepancy["report_audit"] or discrepancy["cache_audit"]:
            with st.expander("Source exclusions and warnings"):
                interactive_table(
                    _frame(discrepancy["report_audit"] + discrepancy["cache_audit"]),
                    key=_widget_key(f"method:discrepancy-audit:{choice[1]}"),
                )
    else:
        st.subheader("Planned task coverage")
        plans = compatible_plan_paths(artifacts, choice[1])
        if plans:
            plan_path = st.selectbox("Persisted producer plan", plans, key=_widget_key(f"method-plan:{choice[1]}"))
            try:
                plan_result = load_plan_reconciliation(root, plan_path, choice[1], source["rows"])
            except (OSError, ValueError, KeyError) as error:
                st.warning(f"Plan cannot establish expected coverage: {error}")
            else:
                scoped_plan_rows = [item for item in plan_result["rows"] if item["experiment_run"] in selected_runs]
                if plan_result["plan_run"] in selected_runs:
                    unsupported = [
                        name
                        for name, (chosen, available) in selected_filters.items()
                        if chosen != available and name not in {"model_name", "feature_set", "hyperparameter_mode"}
                    ]
                    for field in ("model_name", "feature_set", "hyperparameter_mode"):
                        if field not in selected_filters:
                            continue
                        chosen_values, available = selected_filters[field]
                        if chosen_values == available:
                            continue
                        if field == "hyperparameter_mode":
                            chosen_values = {
                                {"Default Hyperparameters": "default", "Optimized Hyperparameters": "optimized"}.get(
                                    value, value
                                )
                                for value in chosen_values
                            }
                        scoped_plan_rows = [item for item in scoped_plan_rows if item[field] in chosen_values]
                    st.caption(
                        f"Validated stable producer plan snapshot · SHA-256 {plan_result['plan_sha256']} · "
                        f"published {plan_result['published_utc'] or 'unknown'} · "
                        f"Run {plan_result['plan_run']} · family {plan_result['plan_family']}. "
                        "The sidecar has no configuration fingerprint. Resource-pending tasks remain eligible "
                        "and incomplete at publication time. This snapshot does not track live execution."
                    )
                    eligible = sum(item["plan_eligible"] is True for item in scoped_plan_rows)
                    complete = sum(
                        item["plan_eligible"] is True and item["status"] == "completed" for item in scoped_plan_rows
                    )
                    if unsupported:
                        st.info(
                            "Expected coverage for the current cohort is unknown: the producer plan does not "
                            f"record selected {', '.join(unsupported)} filter values for missing tasks."
                        )
                    else:
                        st.metric("Eligible planned tasks with observed weighted F1", f"{complete:,} / {eligible:,}")
                        st.caption(
                            f"Coverage within declared plan and selected filters: {complete / eligible:.1%}"
                            if eligible
                            else "No eligible planned tasks"
                        )
                    observed_skip = sum(
                        item["plan_eligible"] is False and item["status"] == "completed" for item in scoped_plan_rows
                    )
                    st.caption(
                        f"Observed despite planner skip flag: {observed_skip:,}; out-of-plan observations: "
                        f"{sum(item['status'] == 'out_of_plan' for item in scoped_plan_rows):,}. "
                        "Neither state is counted as an eligible planned completion."
                    )
                    frame = _frame(scoped_plan_rows)
                    interactive_table(frame, key=_widget_key(f"method:plan:{choice[1]}"))
                    st.download_button(
                        "Download complete plan reconciliation (CSV)",
                        _csv(frame),
                        "plan-reconciliation.csv",
                        "text/csv",
                    )
                    _publication_controls(
                        frame,
                        "plan_reconciliation",
                        {
                            **publication_context,
                            "plan": plan_path,
                            "plan_sha256": plan_result["plan_sha256"],
                            "plan_run": plan_result["plan_run"],
                            "eligible_tasks_in_displayed_scope": eligible if not unsupported else None,
                            "expected_coverage_known": not unsupported,
                        },
                    )
                    counts = (
                        frame.groupby(
                            [
                                "experiment_run",
                                "model_name",
                                "feature_set",
                                "hyperparameter_mode",
                                "augmentation_ratio",
                                "plan_eligible",
                                "status",
                            ],
                            dropna=False,
                        )
                        .size()
                        .reset_index(name="tasks")
                    )
                    with st.expander("Coverage by run and methodology"):
                        interactive_table(counts, key=_widget_key(f"method:plan-counts:{choice[1]}"))
                else:
                    st.info(
                        "The selected producer plan covers another run. Expected totals for these runs are unknown."
                    )
                unknown = sorted(set(selected_runs) - {plan_result["plan_run"]})
                if unknown:
                    st.info(
                        f"No verified plan selected for runs {unknown}; their expected totals and percentages are"
                        " unknown."
                    )
        else:
            st.info("No compatible persisted producer plan. Expected tasks and coverage percentage are unknown.")
        st.caption(
            "Observed rows and source exclusions are shown below; absent tasks are unknown without a verified plan."
        )
        st.metric("Source exclusions and matching decisions", len(source_audit) + len(result["audit"]))
        if source_audit:
            st.subheader("Source audit")
            interactive_table(_frame(source_audit), key=_widget_key(f"method:source-audit:{choice[1]}"))
        if result["audit"]:
            st.subheader("Matching audit")
            interactive_table(_frame(result["audit"]), key=_widget_key(f"method:matching-audit:{choice[1]}"))
        if not source_audit and not result["audit"]:
            interactive_table(_frame(rows), key=_widget_key(f"method:observations:{choice[1]}"))
