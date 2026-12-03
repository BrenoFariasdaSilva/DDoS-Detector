"""Register research transformations independently of navigation."""

from Dashboards.research.classification import classification_analyses
from Dashboards.research.automl import automl_analyses
from Dashboards.research.explainability import explainability_analyses
from Dashboards.research.contracts import Analyzer
from Dashboards.research.converter import conversion_analyses
from Dashboards.research.descriptor import descriptor_analyses
from Dashboards.research.dataset_compatibility import compatibility_analyses
from Dashboards.research.extra_trees import extra_trees_analyses
from Dashboards.research.features import feature_analyses
from Dashboards.research.ranking_stability import ranking_stability_analyses
from Dashboards.research.ga import ga_analyses
from Dashboards.research.hpo import hpo_analyses
from Dashboards.research.pareto import pareto_analyses
from Dashboards.research.pca import pca_analyses
from Dashboards.research.pca_loadings import loading_analyses
from Dashboards.research.wgangp import wgangp_analyses
from Dashboards.research.wgan_quality import quality_analyses
from Dashboards.research.statistical import statistical_analyses
from Dashboards.research.friedman import friedman_analyses
from Dashboards.research.stacking import stacking_analyses
from Dashboards.research.repeated import repeated_analyses
from Dashboards.research.repeated_pareto import repeated_pareto_analyses

ANALYZERS: dict[str, tuple[Analyzer, ...]] = {
    "converter": (conversion_analyses,),
    "descriptor": (descriptor_analyses, compatibility_analyses),
    "ga": (feature_analyses, ga_analyses),
    "rfe": (feature_analyses, ranking_stability_analyses),
    "extra_trees": (feature_analyses, extra_trees_analyses),
    "hpo": (hpo_analyses,),
    "pca": (pca_analyses, loading_analyses),
    "wgangp": (wgangp_analyses, quality_analyses),
    "stacking": (
        stacking_analyses,
        repeated_analyses,
        repeated_pareto_analyses,
        classification_analyses,
        automl_analyses,
        explainability_analyses,
        pareto_analyses,
        statistical_analyses,
        friedman_analyses,
    ),
}


def analysis_providers(producer):
    """Return registered analytical providers without executing transformations."""
    return ANALYZERS.get(producer, ())


def analyze(producer, frame, raw=None):
    """Dispatch registered analyses for the selected artifact only."""
    return [
        result
        for analyzer in ANALYZERS.get(producer, ())
        for result in analyzer(frame, raw)
    ]
