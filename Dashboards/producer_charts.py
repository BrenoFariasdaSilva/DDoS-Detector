"""Schema-aware interactive research visualizations."""

from dataclasses import dataclass

import pandas as pd
import plotly.express as px
import streamlit as st
from Dashboards.theme import plotly_chart


@dataclass(frozen=True)
class ChartSpec:
    """Define an observation-level chart."""

    title: str
    x: str
    y: str
    color: str | None = None


SELECTION_CHARTS = (
    ChartSpec("Held-out F1 by classifier", "model", "test_f1_score"),
    ChartSpec("Held-out accuracy by classifier", "model", "test_accuracy"),
    ChartSpec(
        "CV versus held-out F1",
        "cv_f1_score",
        "test_f1_score",
        "model",
    ),
    ChartSpec(
        "Feature extraction cost",
        "model",
        "feature_extraction_time_s",
    ),
    ChartSpec(
        "Training cost versus test F1",
        "training_time_s",
        "test_f1_score",
        "model",
    ),
    ChartSpec(
        "Test F1 versus accuracy",
        "test_accuracy",
        "test_f1_score",
        "model",
    ),
)

CHARTS = {
    "descriptor": (
        ChartSpec(
            "Dataset sample counts",
            "Dataset Name",
            "Number of Samples",
        ),
        ChartSpec(
            "Dataset dimensionality",
            "Dataset Name",
            "Number of Features",
        ),
        ChartSpec("Dataset storage", "Dataset Name", "Size (GB)"),
        ChartSpec("Missing values", "Dataset Name", "Missing Values"),
        ChartSpec(
            "Samples before and after preprocessing",
            "original_num_rows",
            "rows_after_preprocessing",
        ),
        ChartSpec(
            "Rows removed for NaN values",
            "Dataset Name",
            "removed_rows_nan",
        ),
        ChartSpec(
            "Rows removed for infinite values",
            "Dataset Name",
            "removed_rows_inf",
        ),
        ChartSpec(
            "Removed zero-variance features",
            "Dataset Name",
            "removed_zero_variance_features",
        ),
    ),
    "ga": (
        SELECTION_CHARTS
        + (
            ChartSpec(
                "Test F1 across GA runs",
                "run_index",
                "test_f1_score",
                "model",
            ),
            ChartSpec(
                "GA elapsed time across runs",
                "run_index",
                "elapsed_run_time",
                "model",
            ),
        )
    ),
    "hpo": (
        ChartSpec("Best CV F1", "model", "best_cv_f1_score"),
        ChartSpec("Held-out accuracy", "model", "accuracy"),
        ChartSpec("Optimization runtime", "model", "elapsed_time_s"),
        ChartSpec(
            "Feature count versus best CV F1",
            "n_features",
            "best_cv_f1_score",
            "model",
        ),
        ChartSpec(
            "Optimization cost versus CV F1",
            "elapsed_time_s",
            "best_cv_f1_score",
            "model",
        ),
        ChartSpec(
            "CV F1 versus held-out accuracy",
            "best_cv_f1_score",
            "accuracy",
            "model",
        ),
        ChartSpec(
            "Performance by feature selection",
            "feature_selection_method",
            "best_cv_f1_score",
            "model",
        ),
    ),
    "pca": (
        SELECTION_CHARTS
        + (
            ChartSpec(
                "Components versus explained variance",
                "n_components",
                "explained_variance",
                "model",
            ),
            ChartSpec(
                "Components versus test F1",
                "n_components",
                "test_f1_score",
                "model",
            ),
            ChartSpec(
                "Components versus extraction time",
                "n_components",
                "feature_extraction_time_s",
                "model",
            ),
        )
    ),
    "rfe": SELECTION_CHARTS,
    "extra_trees": (
        SELECTION_CHARTS
        + (
            ChartSpec(
                "Feature importance",
                "feature_name",
                "extra_trees_importance",
                "selected",
            ),
            ChartSpec(
                "Importance ranking",
                "importance_rank",
                "extra_trees_importance",
            ),
            ChartSpec(
                "Selected feature count",
                "model",
                "actual_selected_feature_count",
            ),
        )
    ),
    "stacking": (
        ChartSpec(
            "Weighted F1 by classifier",
            "model_name",
            "weighted_f1_score",
            "feature_set",
        ),
        ChartSpec(
            "Accuracy by classifier",
            "model_name",
            "accuracy",
            "feature_set",
        ),
        ChartSpec(
            "Repeated-run F1",
            "experiment_run",
            "weighted_f1_score",
            "model_name",
        ),
        ChartSpec(
            "Repeated-run accuracy",
            "experiment_run",
            "accuracy",
            "model_name",
        ),
        ChartSpec(
            "Augmentation ratio versus F1",
            "augmentation_ratio",
            "weighted_f1_score",
            "model_name",
        ),
        ChartSpec(
            "Feature-set performance",
            "feature_set",
            "weighted_f1_score",
            "model_name",
        ),
        ChartSpec(
            "Hyperparameter-mode performance",
            "hyperparameter_mode",
            "weighted_f1_score",
            "model_name",
        ),
        ChartSpec(
            "Runtime versus weighted F1",
            "elapsed_time_s",
            "weighted_f1_score",
            "model_name",
        ),
        ChartSpec(
            "Inference time versus accuracy",
            "inference_time_s",
            "accuracy",
            "model_name",
        ),
        ChartSpec("FPR versus FNR", "fpr", "fnr", "model_name"),
        ChartSpec(
            "Macro versus weighted F1",
            "macro_f1_score",
            "weighted_f1_score",
            "model_name",
        ),
        ChartSpec(
            "Matched F1 changes",
            "experiment_run",
            "delta_weighted_f1_score",
            "candidate",
        ),
        ChartSpec(
            "Matched accuracy changes",
            "experiment_run",
            "delta_accuracy",
            "candidate",
        ),
        ChartSpec(
            "Matched runtime changes",
            "experiment_run",
            "delta_elapsed_time_s",
            "candidate",
        ),
        ChartSpec(
            "Baseline versus candidate F1",
            "baseline_weighted_f1_score",
            "candidate_weighted_f1_score",
        ),
        ChartSpec(
            "Within-cohort classifier ranks",
            "model_name",
            "cohort_rank",
            "feature_set",
        ),
        ChartSpec(
            "Repeated-run F1 means",
            "configuration_index",
            "Weighted F1-Score Mean",
        ),
        ChartSpec(
            "Repeated-run accuracy means",
            "configuration_index",
            "Accuracy Mean",
        ),
        ChartSpec(
            "Cache coverage by run",
            "experiment_run",
            "observations",
            "cache_family",
        ),
    ),
    "wgangp": (
        ChartSpec("Critic loss by training step", "steps", "loss_D"),
        ChartSpec("Generator loss by training step", "steps", "loss_G"),
        ChartSpec("Gradient penalty by training step", "steps", "gp"),
        ChartSpec("Wasserstein estimate by training step", "steps", "wasserstein"),
        ChartSpec("Real critic score by training step", "steps", "D_real"),
        ChartSpec("Generated critic score by training step", "steps", "D_fake"),
        ChartSpec(
            "Critic convergence",
            "epoch",
            "critic_loss",
            "original_file",
        ),
        ChartSpec(
            "Generator convergence",
            "epoch",
            "generator_loss",
            "original_file",
        ),
        ChartSpec(
            "Gradient penalty",
            "epoch",
            "gp",
            "original_file",
        ),
        ChartSpec(
            "Wasserstein estimate",
            "epoch",
            "wasserstein",
            "original_file",
        ),
        ChartSpec("Critic training history", "epoch", "loss_D"),
        ChartSpec("Generator training history", "epoch", "loss_G"),
        ChartSpec(
            "Synthetic sample counts",
            "original_file",
            "generated_num_samples",
        ),
        ChartSpec(
            "Generation ratios",
            "original_file",
            "generated_ratio",
        ),
        ChartSpec(
            "Generation runtime",
            "original_file",
            "generated_time_s",
        ),
        ChartSpec(
            "Training runtime",
            "original_file",
            "training_time_s",
        ),
        ChartSpec(
            "Generation cost versus sample count",
            "generated_num_samples",
            "generated_time_s",
        ),
    ),
}


def available_charts(
    producer: str,
    columns: set[str],
    numeric_columns: set[str],
) -> tuple[ChartSpec, ...]:
    """Return only charts supported by the selected artifact."""
    return tuple(spec for spec in CHARTS.get(producer, ()) if spec.x in columns and spec.y in numeric_columns)


def render_producer_charts(
    frame: pd.DataFrame,
    numeric: dict[str, pd.Series],
    producer: str,
    key: str,
) -> None:
    """Render schema-aware observations without pooling artifacts."""
    choices = available_charts(
        producer,
        set(frame.columns),
        set(numeric),
    )

    if not choices:
        return

    st.subheader("Producer-specific analytics")

    spec = st.selectbox(
        "Research visualization",
        choices,
        format_func=lambda item: item.title,
        key=f"producer-specific-chart:{key}",
    )

    data = frame.head(5000).copy()
    data[spec.y] = numeric[spec.y].loc[data.index]

    if spec.x in numeric:
        data[spec.x] = numeric[spec.x].loc[data.index]

    color = spec.color

    if color is None or color not in data.columns or data[color].nunique(dropna=True) > 30:
        color = None

    data = data.dropna(subset=[spec.x, spec.y])

    if data.empty:
        st.info("No valid observations for this visualization.")
        return

    figure = px.scatter(
        data,
        x=spec.x,
        y=spec.y,
        color=color,
        title=spec.title,
    )

    plotly_chart(
        figure,
        width="stretch",
        key="producer-specific-plot",
    )

    st.caption(
        "Each point is one persisted observation. Distinct experiment configurations are not assumed equivalent."
    )

    if len(frame) > 5000:
        st.caption("Visualization limited to 5,000 filtered observations.")
