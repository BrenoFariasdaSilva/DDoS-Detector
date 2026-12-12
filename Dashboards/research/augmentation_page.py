"""Present bounded Stacking observations to the isolated comparison grid."""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from Dashboards.research.augmentation_pairs import load_pairs


@dataclass(frozen=True)
class Metric:
    """Define one scalar field, its display units and preferred direction."""

    field: str
    label: str
    short: str
    direction: int = 1
    unit: str = "score"
    digits: int = 5


METRICS = (
    Metric("weighted_f1_score", "Weighted F1", "F1"),
    Metric("accuracy", "Accuracy (ACC)", "Accuracy"),
    Metric("macro_f1_score", "Macro F1", "Macro F1"),
    Metric("weighted_precision", "Weighted Precision", "Precision"),
    Metric("weighted_recall", "Weighted Recall", "Recall"),
    Metric("fpr", "FPR", "FPR", -1),
    Metric("fnr", "FNR", "FNR", -1),
    *(
        Metric(field + "_time_s", label + " Time", label + " time", -1, "seconds", 3)
        for field, label in (
            ("elapsed", "Elapsed"),
            ("preprocessing", "Preprocessing"),
            ("feature_selection", "Feature selection"),
            ("hyperparameter_optimization", "Hyperparameter optimization"),
            ("training", "Training"),
            ("inference", "Inference"),
        )
    ),
    Metric("n_samples_train", "Training samples", "Train", 0, "samples", 0),
    Metric("n_samples_test", "Test samples", "Test", 0, "samples", 0),
)


def scalar(value, metric: Metric) -> float | int | None:
    """Preserve true zeros while rejecting malformed and out-of-domain measurements."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(value, bool) or not isfinite(number) or number < 0:
        return None
    if metric.unit == "samples":
        return int(number) if number.is_integer() and 0 < number < 2**53 else None
    return None if metric.unit == "score" and number > 1 else number


def grid_data(pairs: list[dict], ratios: list[str], dataset: str) -> dict:
    """Send only compact scalar vectors and safe display identities to the browser."""
    available: set[str] = set()

    def vector(record):
        values = []
        for metric in METRICS:
            number = scalar(record.get(metric.field), metric)
            if number is not None:
                available.add(metric.field)
            values.append(number)
        return values

    rows = []
    for pair in sorted(pairs, key=lambda item: item["identity"]):
        base = pair["baseline"]
        cells = [
            int(base["experiment_run"]),
            base["feature_set"],
            int(base["n_features"]),
            base["model_name"],
            base["hyperparameter_mode"].split()[0].capitalize(),
        ]
        rows.append(
            {
                "cells": cells,
                "source": f"{base['source_artifact']} · row {base['source_row']}",
                "scores": {"0%": vector(base), **{k: vector(v) for k, v in pair["candidates"].items()}},
            }
        )
    metrics = [dict(asdict(m), index=i) for i, m in enumerate(METRICS) if m.field in available]
    return {"rows": rows, "ratios": ratios, "metrics": metrics, "dataset": dataset}


def augmentation_page(root: Path, artifacts: list, dataset: str) -> None:
    """Refresh observations from the same inventory scope as the other dashboard pages."""
    import streamlit as st

    pairs, ratios, audit = load_pairs(root, artifacts)
    if not pairs:
        st.header("Data augmentation × original training")
        st.info("No eligible original-only baselines in this scope. Refresh result inventory after a run completes.")
    else:
        st.html(
            '<style>[data-testid="stMainBlockContainer"].block-container {'
            'max-width:2100px; padding:4.6rem clamp(12px, 1.5vw, 24px) 3rem}</style>'
        )
        assets = Path(__file__).parent
        grid = st.components.v2.component(
            "augmentation_comparison",
            css=(assets / "augmentation.css").read_text(encoding="utf-8"),
            js=(assets / "augmentation.js").read_text(encoding="utf-8"),
        )
        grid(data=grid_data(pairs, ratios, dataset), key="augmentation_comparison")
        if not ratios:
            st.info("No augmented training results in this scope.")
    if audit:
        unmatched = sum(" · unmatched · " in notice for notice in audit)
        with st.expander(f"Pairing audit · {unmatched} unmatched · {len(audit)} total notices"):
            st.text("\n".join(audit[:100]))
            if len(audit) > 100:
                st.caption("Showing the first 100 notices.")
