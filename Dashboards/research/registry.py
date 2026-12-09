"""Register research transformations independently of navigation."""

from Dashboards.research.classification import classification_analyses
from Dashboards.research.automl import automl_analyses
from Dashboards.research.fanova import fanova_analyses, study_metadata_analyses
from Dashboards.research.explainability import explainability_analyses
from Dashboards.research.contracts import Analyzer
from Dashboards.research.converter import conversion_analyses
from Dashboards.research.descriptor import descriptor_analyses
from Dashboards.research.dataset_compatibility import compatibility_analyses
from Dashboards.research.descriptor_sets import (
    feature_universe_analyses,
    class_drift_analyses,
)
from Dashboards.research.extra_trees import extra_trees_analyses
from Dashboards.research.features import feature_analyses
from Dashboards.research.ranking_stability import ranking_stability_analyses
from Dashboards.research.rank_comparisons import selection_size_analyses
from Dashboards.research.rfe_folds import fold_analyses
from Dashboards.research.ga import ga_analyses
from Dashboards.research.ga_population import population_analyses
from Dashboards.research.hpo import hpo_analyses
from Dashboards.research.hpo_states import trial_state_analyses
from Dashboards.research.pareto import pareto_analyses
from Dashboards.research.pca import pca_analyses
from Dashboards.research.pca_loadings import loading_analyses
from Dashboards.research.wgangp import wgangp_analyses
from Dashboards.research.wgan_quality import quality_analyses
from Dashboards.research.wgan_correlations import correlation_analyses
from Dashboards.research.wgan_distribution import distribution_analyses
from Dashboards.research.wgan_validation_utility import validation_utility_analyses
from Dashboards.research.statistical import statistical_analyses
from Dashboards.research.friedman import friedman_analyses
from Dashboards.research.stacking import stacking_analyses
from Dashboards.research.lifecycle import lifecycle_analyses
from Dashboards.research.repeated import repeated_analyses
from Dashboards.research.repeated_pareto import repeated_pareto_analyses

ANALYZERS: dict[str, tuple[Analyzer, ...]] = {
    "converter": (conversion_analyses,),
    "descriptor": (
        descriptor_analyses,
        compatibility_analyses,
        feature_universe_analyses,
        class_drift_analyses,
    ),
    "ga": (feature_analyses, ga_analyses, population_analyses),
    "rfe": (
        feature_analyses,
        ranking_stability_analyses,
        selection_size_analyses,
        fold_analyses,
    ),
    "extra_trees": (feature_analyses, extra_trees_analyses),
    "hpo": (hpo_analyses, trial_state_analyses),
    "pca": (pca_analyses, loading_analyses),
    "wgangp": (
        wgangp_analyses,
        quality_analyses,
        correlation_analyses,
        distribution_analyses,
        validation_utility_analyses,
    ),
    "stacking": (
        stacking_analyses,
        repeated_analyses,
        repeated_pareto_analyses,
        classification_analyses,
        automl_analyses,
        study_metadata_analyses,
        fanova_analyses,
        explainability_analyses,
        pareto_analyses,
        statistical_analyses,
        friedman_analyses,
        lifecycle_analyses,
    ),
}


def analysis_providers(producer, frame=None, raw=None):
    """Prefer native artifact-specific analyses without computing any transformations."""
    providers = ANALYZERS.get(producer, ())
    if frame is None:
        return providers
    columns = set(frame.columns)
    preferred = None
    if producer == "stacking":
        if {"true_label", "per_class_f1_scores", "label"} & columns or isinstance(raw, list):
            preferred = classification_analyses
        if isinstance(raw, dict):
            if raw.get("event_kind") in {
                "stacking_cache_persistence",
                "stacking_coordinator_transition",
            }:
                preferred = lifecycle_analyses
            elif raw.get("study_kind") == "automl_optuna":
                preferred = study_metadata_analyses
            elif "best_stacking_config" in raw:
                preferred = automl_analyses
            elif "per_class" in raw or any(isinstance(value, dict) and "f1-score" in value for value in raw.values()):
                preferred = classification_analyses
        if {"trial_number", "value", "state", "duration_s"}.issubset(columns):
            preferred = automl_analyses
        if {"cache_family", "cache_identity", "experiment_run"}.issubset(columns):
            preferred = stacking_analyses
        if "classifier_type" in columns and frame.classifier_type.astype(str).str.startswith("AutoML").any():
            preferred = automl_analyses
        if "feature" in columns and columns.intersection(
            {"shap_importance", "permutation_importance_mean", "model_importance"}
        ):
            preferred = explainability_analyses
    elif (
        producer == "hpo"
        and isinstance(raw, dict)
        and ("evaluation_state" in raw or raw.get("search_method") == "grid")
    ):
        preferred = trial_state_analyses
    elif producer == "rfe" and isinstance(raw, dict) and "folds" in raw:
        preferred = fold_analyses
    elif producer == "ga" and isinstance(raw, dict) and "population_count" in raw:
        preferred = population_analyses
    elif producer == "ga" and (isinstance(raw, dict) or "mask" in columns):
        preferred = ga_analyses
    elif producer == "pca" and isinstance(raw, dict) and "component_coefficients" in raw:
        preferred = loading_analyses
    elif (
        producer == "wgangp"
        and isinstance(raw, dict)
        and raw.get("evaluation_population") == "real_validation"
        and isinstance(raw.get("classifiers"), dict)
    ):
        preferred = validation_utility_analyses
    if preferred in providers:
        return (
            preferred,
            *(provider for provider in providers if provider != preferred),
        )
    return providers


def analyze(producer, frame, raw=None):
    """Dispatch registered analyses for the selected artifact only."""
    return [result for analyzer in ANALYZERS.get(producer, ()) for result in analyzer(frame, raw)]
