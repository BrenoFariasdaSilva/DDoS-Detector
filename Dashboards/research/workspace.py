"""Explicit cross-artifact comparisons, with source provenance and bounded reads."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from Dashboards.catalog import Artifact
from Dashboards.readers import read_json, read_table
from Dashboards.research.contracts import Analysis
from Dashboards.research.pca_stability import stability_analyses
from Dashboards.research.metric_relationships import metric_relationships
from Dashboards.research.telemetry_collection import telemetry_collection
from Dashboards.research.coverage import coverage
from Dashboards.research.runtime_coverage import runtime_coverage, same_plan_scope
from Dashboards.research.features import agreement, feature_sets
from Dashboards.research.observation_snapshot import verified_observation_frame
from Dashboards.research.render import render_analyses
from Dashboards.research.source_comparisons import source_analyses


def load_complete_table(root, artifact):
    """Reject partial tables rather than claiming complete cross-artifact statistics."""
    table = read_table(root, artifact.path)
    if table.truncated:
        raise ValueError(f"Truncated artifact: {artifact.path}")
    return pd.DataFrame(table.rows, columns=table.columns)


def observation_frame(root, artifact):
    """Require the production exporter manifest and canonical observation schema."""
    return verified_observation_frame(root, artifact.path)


def research_workspace(root: Path, artifacts: list[Artifact]) -> None:
    """Compare only user-selected artifacts; avoid implicitly combining cache families."""
    st.header("Research workspace")
    mode = st.selectbox(
        "Research analysis",
        [
            "Feature selection agreement",
            "PCA principal subspace stability",
            "Extra Trees ranking variability",
            "Experimental completeness",
            "Cross-dataset and hardware observations",
            "Metric correlations and confidence intervals",
            "Paired equivalence testing",
            "Recorded producer telemetry",
            "Synthetic quality and downstream observations",
        ],
    )
    try:
        if mode == "Synthetic quality and downstream observations":
            from Dashboards.research.synthetic_utility import utility_analyses

            quality = st.multiselect(
                "Quality source snapshots",
                [
                    item
                    for item in artifacts
                    if item.path.endswith(".synthetic_quality_meta.json")
                ],
                format_func=lambda item: item.path,
                max_selections=20,
            )
            evaluations = st.multiselect(
                "Fresh evaluation observations",
                [
                    item
                    for item in artifacts
                    if item.path.endswith(".synthetic_utility_meta.json")
                ],
                format_func=lambda item: item.path,
                max_selections=200,
            )
            if quality and evaluations:
                if (
                    sum(item.size_bytes for item in [*quality, *evaluations])
                    > 32 * 1024**2
                ):
                    raise ValueError("Selected observations exceed 32 MiB")
                render_analyses(
                    utility_analyses(
                        {item.path: read_json(root, item.path) for item in quality},
                        {item.path: read_json(root, item.path) for item in evaluations},
                    ),
                    "synthetic-utility",
                )
        elif mode == "Recorded producer telemetry":
            kind = st.selectbox("Telemetry producer", ["ga", "hpo", "stacking"])
            suffix = {
                "ga": ".population_meta.json",
                "hpo": ".trial_meta.json",
                "stacking": ".lifecycle_meta.json",
            }[kind]
            options = [
                item
                for item in artifacts
                if item.producer == kind and item.path.endswith(suffix)
            ]
            chosen = st.multiselect(
                "Recorded events",
                options,
                format_func=lambda item: item.path,
                max_selections=200,
            )
            if not chosen:
                return
            if sum(item.size_bytes for item in chosen) > 32 * 1024**2:
                raise ValueError("Selected telemetry exceeds 32 MiB")
            if len({item.dataset for item in chosen}) != 1:
                raise ValueError("Choose telemetry from one dataset scope")
            render_analyses(
                telemetry_collection(
                    {item.path: read_json(root, item.path) for item in chosen}, kind
                ),
                "telemetry-collection",
            )
        elif mode == "Extra Trees ranking variability":
            from Dashboards.research.rank_comparisons import importance_stability

            chosen = st.multiselect(
                "Full Extra Trees ranking artifacts",
                [
                    item
                    for item in artifacts
                    if item.producer == "extra_trees" and item.kind == "csv"
                ],
                format_func=lambda item: item.path,
                max_selections=8,
            )
            if len(chosen) < 2:
                return
            if (
                len({item.dataset for item in chosen}) != 1
                or sum(item.size_bytes for item in chosen) > 32 * 1024**2
            ):
                raise ValueError("Select one dataset scope within 32 MiB")
            render_analyses(
                importance_stability(
                    {item.path: load_complete_table(root, item) for item in chosen}
                ),
                "importance-stability",
            )
        elif mode == "PCA principal subspace stability":
            chosen = st.multiselect(
                "PCA coefficient sidecars (same preprocessing)",
                [
                    item
                    for item in artifacts
                    if item.producer == "pca"
                    and item.kind == "json"
                    and item.path.endswith(".variance.json")
                ],
                format_func=lambda item: item.path,
                max_selections=8,
            )
            if len(chosen) < 2:
                return
            if len({item.dataset for item in chosen}) != 1:
                raise ValueError("Choose PCA artifacts from the same dataset scope")
            render_analyses(
                stability_analyses(
                    {item.path: read_json(root, item.path) for item in chosen}
                ),
                "pca-stability",
            )
        elif mode == "Feature selection agreement":
            options = [
                item
                for item in artifacts
                if item.producer in {"ga", "rfe", "extra_trees"}
                and item.kind in {"csv", "json"}
            ]
            chosen = st.multiselect(
                "Selection artifacts (same feature universe)",
                options,
                format_func=lambda item: item.path,
                max_selections=8,
            )
            if not chosen:
                return
            if len({item.dataset for item in chosen}) != 1:
                raise ValueError("Choose artifacts from the same dataset scope")
            selections = {}
            for artifact in chosen:
                frame = (
                    load_complete_table(root, artifact)
                    if artifact.kind == "csv"
                    else pd.DataFrame()
                )
                raw = (
                    read_json(root, artifact.path) if artifact.kind == "json" else None
                )
                for key, names in feature_sets(frame, raw).items():
                    if len(selections) >= 200:
                        raise ValueError(
                            "Select fewer artifacts: 200 selection record budget"
                        )
                    selections[f"{artifact.producer}: {artifact.path} [{key}]"] = names
            render_analyses(
                [
                    Analysis(
                        "Pairwise feature selection agreement",
                        agreement(selections),
                        note="Jaccard overlap of explicitly persisted feature names. Verify identical source feature universe; PCA is excluded.",
                    )
                ],
                "agreement",
            )
        else:
            options = [
                item
                for item in artifacts
                if item.producer == "stacking"
                and item.kind == "csv"
                and Path(item.path).name == "Observations.csv"
                and "statistics" in item.path.casefold().split("/")
            ]
            chosen = st.multiselect(
                "Verified observation reports",
                options,
                format_func=lambda item: item.path,
                max_selections=4,
            )
            if not chosen:
                return
            frames = [
                observation_frame(root, item).assign(
                    source_artifact=item.path, dataset_scope=item.dataset
                )
                for item in chosen
            ]
            if mode == "Paired equivalence testing":
                from Dashboards.research.equivalence import equivalence_analyses
                from Dashboards.views import filter_frame
                from Dashboards.profiles import PROFILES
                from utils.stacking import statistics_analysis as stats

                if len(frames) != 1:
                    raise ValueError("Choose one verified observation report")
                cohort = filter_frame(
                    frames[0], PROFILES["stacking"].dimensions, "equivalence"
                )
                dimension = st.selectbox("Matched dimension", stats.DIMENSIONS)
                metric = st.selectbox("Equivalence metric", stats.METRICS)
                margin = st.number_input(
                    "Predeclared symmetric margin (metric units)",
                    min_value=0.0,
                    value=0.0,
                    format="%.6f",
                )
                alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1)
                if margin > 0 and st.checkbox(
                    "I have specified the margin independently of the observed results"
                ):
                    render_analyses(
                        equivalence_analyses(cohort, dimension, metric, margin, alpha),
                        "equivalence",
                    )
            elif mode == "Metric correlations and confidence intervals":
                if len(frames) != 1:
                    raise ValueError("Choose exactly one verified observation report")
                from Dashboards.normalization import numeric_series
                from Dashboards.views import filter_frame
                from Dashboards.profiles import PROFILES

                cohort = filter_frame(
                    frames[0], PROFILES["stacking"].dimensions, "metric-relationships"
                )
                available = list(numeric_series(cohort))
                metrics = st.multiselect("Metrics", available, max_selections=12)
                confidence = st.selectbox(
                    "Confidence level", [0.90, 0.95, 0.99], index=1
                )
                if metrics:
                    render_analyses(
                        metric_relationships(cohort, metrics, confidence),
                        "metric-relationships",
                    )
            elif mode == "Experimental completeness":
                if len(frames) != 1:
                    raise ValueError(
                        "Coverage requires one observation report and one explicit matching plan"
                    )
                plans = [
                    item
                    for item in artifacts
                    if item.kind == "json"
                    and item.path.endswith(".plan_meta.json")
                    and same_plan_scope(item.path, chosen[0].path)
                ]
                stored = st.selectbox(
                    "Persisted runtime plan",
                    [None, *plans],
                    format_func=lambda item: (
                        item.path if item else "Upload a manual plan"
                    ),
                )
                if stored is not None:
                    result = runtime_coverage(
                        read_json(root, stored.path),
                        frames[0],
                        stored.path,
                        chosen[0].path,
                    )
                    st.caption(
                        "Plan snapshot states, not live process states. Pending does not mean failed or currently running."
                    )
                    render_analyses(
                        [
                            Analysis("Runtime experiment matrix", result),
                            Analysis(
                                "Runtime plan status counts",
                                result.status.value_counts()
                                .rename_axis("status")
                                .reset_index(name="count"),
                                "status",
                                "count",
                            ),
                        ],
                        "runtime-coverage",
                    )
                    return
                plan = st.file_uploader("Expected experiment plan (JSON)", type="json")
                st.caption(
                    "Expected records: cache_family, cache_identity (8 fields), experiment_run, optional skip. Absence is pending, not failure."
                )
                if plan is not None:
                    if plan.size > 8 * 1024**2:
                        raise ValueError("Plan exceeds 8 MiB")
                    result = coverage(json.loads(plan.getvalue()), frames[0])
                    render_analyses(
                        [Analysis("Expected experiment matrix", result)], "coverage"
                    )
            else:
                render_analyses(source_analyses(frames), "cross-dataset")
    except (OSError, ValueError, KeyError) as error:
        st.error(str(error))
