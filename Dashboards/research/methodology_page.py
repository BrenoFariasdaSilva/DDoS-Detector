"""Read-only methodology comparisons over one explicitly selected result source."""

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from Dashboards.analytics import export_csv
from Dashboards.research import methodology_analysis as analysis
from Dashboards.research.methodology_source import load_source, source_options
from Dashboards.table_view import interactive_table
from Dashboards.theme import plotly_chart
from utils.stacking.statistics_analysis import METRICS, level


def _frame(rows):
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _csv(frame):
    return export_csv(frame.columns, frame.itertuples(index=False, name=None))


def _four_table_zip(tables, source, scope, weight):
    """Export complete analytical tables in memory, with reproducibility metadata."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, frame in tables.items():
            archive.writestr(f"{name}.csv", _csv(frame))
        archive.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": 1,
                    "source": source,
                    "scope": scope,
                    "combined_f1_weight": weight,
                    "delta_orientation": "candidate minus baseline",
                    "rows": {name: len(frame) for name, frame in tables.items()},
                },
                indent=2,
                allow_nan=False,
            ),
        )
    return output.getvalue()


def methodology_page(root: Path, artifacts) -> None:
    """Choose one source and cohort, then render only the requested analysis."""
    st.header("Methodology Comparison")
    st.caption("Observed results only. Matched configuration differences are descriptive, not causal estimates.")
    options = source_options(artifacts)
    if not options:
        st.info("No supported Stacking observation reports or active cache results in this dataset scope.")
        return
    choice = st.selectbox("Result source", options, format_func=lambda option: option[0], key="method-source")
    if st.button("Refresh methodology source"):
        st.rerun()
    try:
        rows = load_source(root, choice[1])
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Source cannot be analyzed as a complete snapshot: {error}")
        return
    if not rows:
        st.info("No completed canonical observations in this source.")
        return
    st.caption(f"{choice[2]} · {choice[1]} · {len(rows):,} completed observations")
    runs = sorted({row["experiment_run"] for row in rows})
    selected_runs = st.multiselect("Runs", runs, default=[1] if 1 in runs else runs[:1], key=f"method-runs:{choice[1]}")
    if not selected_runs:
        st.info("Select at least one run.")
        return
    rows = [row for row in rows if row["experiment_run"] in selected_runs]
    for field, label in (
        ("execution_mode", "Execution mode"),
        ("cv_method", "Evaluation protocol"),
        ("classifier_type", "Classifier type"),
        ("model_name", "Model"),
        ("feature_set", "Feature selection"),
        ("hyperparameter_mode", "Hyperparameters"),
    ):
        values = sorted({str(row.get(field)) for row in rows if row.get(field) not in (None, "")})
        if len(values) > 1:
            default = values[:1] if field in {"execution_mode", "cv_method"} else values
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
    metric = st.selectbox("Metric", metrics, key="method-metric")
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
    weight = st.slider("Combined score: weighted F1 share", 0.0, 1.0, 0.5, 0.05)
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
        help="Historical matches lack complete verification metadata; confounded pairs are exploratory.",
    )
    if evidence == "Strict only":
        pairs = [pair for pair in pairs if pair["quality"] == "strict"]
    elif evidence == "Strict and historical":
        pairs = [pair for pair in pairs if pair["quality"] != "confounded"]
    ranked = analysis.rankings(rows, weight=weight)
    tables = {
        "matched_comparison": _frame(pairs),
        "best_f1": _frame(ranked["f1"]),
        "best_accuracy": _frame(ranked["accuracy"]),
        "best_combined": _frame(ranked["combined"]),
    }
    with st.expander("Download complete four-table analysis"):
        if st.button("Prepare four tables", key="method-prepare-tables"):
            st.download_button(
                "Download four tables (ZIP)",
                _four_table_zip(
                    tables,
                    choice[1],
                    {
                        "runs": selected_runs,
                        "dimension": dimension,
                        "baseline": baseline,
                        "candidate": candidate,
                        "metric": metric,
                        "evidence": evidence,
                    },
                    weight,
                ),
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
            "Coverage and audit",
        ),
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
        interactive_table(frame, key=f"method:{key}:{choice[1]}", scope=f"{len(frame):,} complete analytical rows")
        st.download_button("Download complete table (CSV)", _csv(frame), f"{key}.csv", "text/csv")
        delta = f"delta_{metric}"
        if key == "matched_comparison" and delta in frame and "candidate" in frame:
            chart = frame.dropna(subset=[delta]).copy()
            if not chart.empty:
                chart["contrast"] = chart["candidate"].astype(str)
                plotly_chart(
                    px.bar(chart.head(500), x="contrast", y=delta, title="Paired change (candidate − baseline)"),
                    width="stretch",
                    key="method-paired-chart",
                )
                if len(chart) > 500:
                    st.caption(f"Chart displays 500 of {len(chart):,} pairs; table and export are complete.")
    elif view == "Augmentation triples":
        ratios = sorted(
            {level(row, "Augmentation") for row in rows if level(row, "Augmentation")},
            key=lambda item: -1 if item == "Original" else float(item.removeprefix("Augmented ")),
        )
        chosen = st.multiselect("Observed ratios", ratios, default=ratios[:3], max_selections=3)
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
        first = st.selectbox("Factor A", factors)
        second = st.selectbox("Factor B", [factor for factor in factors if factor != first])
        a_levels = sorted({level(row, first) for row in rows})
        b_levels = sorted({level(row, second) for row in rows})
        a = st.multiselect("Two A levels", a_levels, default=a_levels[:2], max_selections=2)
        b = st.multiselect("Two B levels", b_levels, default=b_levels[:2], max_selections=2)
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
        reference = st.selectbox("Reference configuration", identities, format_func=lambda item: labels[item])
        if view == "Joint configuration":
            remaining = [item for item in identities if item != reference]
            if not remaining:
                st.info("Choose a cohort with at least two observed configurations.")
                return
            candidate_identity = st.selectbox(
                "Candidate configuration", remaining, format_func=lambda item: labels[item]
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
        common = st.checkbox("Require common observed runs", value=True)
        aggregate = analysis.aggregate_rankings(rows, weight=weight, common_runs=common)
        name = st.selectbox("Aggregate metric", ("f1", "accuracy", "combined"))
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
    else:
        st.caption("Available completed observations; absent tasks are not inferred without a verified plan.")
        st.metric("Excluded or unmatched decisions", len(result["audit"]))
        interactive_table(_frame(result["audit"] if result["audit"] else rows), key=f"method:audit:{choice[1]}")
