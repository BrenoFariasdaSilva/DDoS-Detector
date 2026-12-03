"""Register research transformations independently of navigation."""

from results_dashboard.research.classification import classification_analyses
from results_dashboard.research.contracts import Analyzer
from results_dashboard.research.converter import conversion_analyses
from results_dashboard.research.descriptor import descriptor_analyses
from results_dashboard.research.extra_trees import extra_trees_analyses
from results_dashboard.research.features import feature_analyses
from results_dashboard.research.ga import ga_analyses
from results_dashboard.research.hpo import hpo_analyses
from results_dashboard.research.pareto import pareto_analyses
from results_dashboard.research.pca import pca_analyses
from results_dashboard.research.wgangp import wgangp_analyses
from results_dashboard.research.statistical import statistical_analyses
from results_dashboard.research.stacking import stacking_analyses

ANALYZERS: dict[str, tuple[Analyzer, ...]] = {}
ANALYZERS["converter"] = (conversion_analyses,)
ANALYZERS["descriptor"] = (*ANALYZERS.get("descriptor", ()), descriptor_analyses)
ANALYZERS["ga"] = (feature_analyses, ga_analyses)
ANALYZERS["rfe"] = (*ANALYZERS.get("rfe", ()), feature_analyses)
ANALYZERS["extra_trees"] = (*ANALYZERS.get("extra_trees", ()), feature_analyses)
ANALYZERS["extra_trees"] = (*ANALYZERS.get("extra_trees", ()), extra_trees_analyses)
ANALYZERS["hpo"] = (*ANALYZERS.get("hpo", ()), hpo_analyses)
ANALYZERS["pca"] = (*ANALYZERS.get("pca", ()), pca_analyses)
ANALYZERS["wgangp"] = (*ANALYZERS.get("wgangp", ()), wgangp_analyses)
ANALYZERS["stacking"] = (stacking_analyses, classification_analyses, pareto_analyses, statistical_analyses)


def analyze(producer, frame, raw=None):
    """Dispatch registered analyses for the selected artifact only."""
    return [result for analyzer in ANALYZERS.get(producer, ()) for result in analyzer(frame, raw)]
