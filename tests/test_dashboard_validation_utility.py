"""Dashboard rendering of explicitly validation-only synthetic utility evidence."""

import pandas as pd

from Dashboards.catalog import classify
from Dashboards.research.registry import analysis_providers
from Dashboards.research.wgan_validation_utility import validation_utility_analyses


def test_validation_report_discovery_and_evidence_tables():
    assert classify("Example/evaluation.validation_utility.json") == ("wgangp", "Example", "json")
    report = {
        "schema_version": 1,
        "evaluation_population": "real_validation",
        "classifiers": {
            "Logistic Regression": {
                "TRTR": {"status": "measured", "weighted_f1": 0.8, "per_class": {"Control": {"recall": 0.9}}},
                "TSTR": {"status": "insufficient_training_classes"},
                "TR+STR": {"status": "measured", "weighted_f1": 0.85, "per_class": {"Control": {"recall": 0.95}}},
            }
        },
        "feature_quality": {
            "classes": {
                "Control": {
                    "distribution": {
                        "schema_version": 1,
                        "features": [{"feature": "PC1", "kolmogorov_smirnov_d": 0.1}],
                        "joint": {"mmd_squared_biased_rbf": 0.002},
                    }
                }
            },
            "between_class_centroid_separations": [{"class_a": "Control", "class_b": "Event", "difference": -0.3}],
        },
    }
    frame = pd.DataFrame()
    assert analysis_providers("wgangp", frame, report)[0] is validation_utility_analyses
    analyses = {
        result.title: result.frame
        for provider in analysis_providers("wgangp", frame, report)
        for result in provider(frame, report)
    }
    utility = analyses["Downstream utility on real validation"].set_index("training condition")
    assert utility.loc["TR+STR", "weighted_f1"] == 0.85
    assert utility.loc["TSTR", "status"] == "insufficient_training_classes"
    assert analyses["Downstream validation by class"]["recall"].tolist() == [0.9, 0.95]
    assert analyses["Class and feature distribution diagnostics"]["feature"].tolist() == ["PC1"]
    assert analyses["Classifier feature-space centroid separation"]["difference"].tolist() == [-0.3]
    test_report = {**report, "evaluation_population": "test"}
    final = {
        result.title
        for provider in analysis_providers("wgangp", frame, test_report)
        for result in provider(frame, test_report)
    }
    assert "Downstream utility on real validation" not in final
