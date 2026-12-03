"""Organize persisted artifacts into research dashboard sections."""

from pathlib import PurePosixPath

from Dashboards.catalog import Artifact

STATISTICS_SECTIONS = {
    "within_runs": "Within-run results and classifier rankings",
    "across_runs": "Across-run statistics and reproducibility",
    "augmentation": "Original versus augmented training",
    "augmentation_ratios": "Augmentation ratio comparisons",
    "hyperparameters": "Default versus optimized hyperparameters",
    "feature_selection": "Feature selection comparisons",
    "classifiers": "Matched classifier comparisons",
    "coverage": "Experiment coverage and provenance",
}


def artifact_section(artifact: Artifact) -> str:
    """Classify one artifact for dashboard navigation."""
    path = PurePosixPath(artifact.path)
    parts = tuple(part.casefold() for part in path.parts)
    name = path.name.casefold()

    if artifact.producer == "stacking":
        if name.endswith(".synthetic_utility_meta.json"):
            return "Synthetic source observations"
        if artifact.kind == "jsonl" or name.endswith(".lifecycle_meta.json"):
            return "Recorded lifecycle and resource telemetry"
        if "statistics" in parts:
            for part in parts:
                if part in STATISTICS_SECTIONS:
                    return STATISTICS_SECTIONS[part]
            return "Statistical report manifest"

        if "automl" in parts or "automl" in name:
            return "AutoML and ensemble results"

        if "confusion" in name or "confusion_matrices" in parts:
            return "Confusion matrices"

        if "explainability" in parts:
            return "Explainability"

        if "cache_results" in parts:
            return "Cached experiments"

        return "Published stacking results"

    if artifact.producer == "descriptor":
        if "preprocessing" in name:
            return "Preprocessing impact"

        if "data_separability" in parts or "tsne" in name:
            return "Dataset separability"

        return "Dataset composition"

    if artifact.producer == "wgangp":
        if "metrics_history" in name:
            return "Training convergence"

        if "quality" in name:
            return "Synthetic data quality"

        if "provenance" in name or "recovery" in name:
            return "Generation provenance"

        if "timing" in name:
            return "Computational time"

        if artifact.kind == "image":
            return "Generated visualizations"

        return "Augmentation results"

    if artifact.producer == "hpo":
        if "trial" in name:
            return "Optimization trials"

        if artifact.kind == "json":
            return "Optimized parameter metadata"

        return "Optimization performance"

    if artifact.kind == "image":
        return "Published visualizations"

    if artifact.kind == "json":
        return "Selected features and metadata"

    return "Evaluation results"
