"""Regression tests for producer-backed scientific dashboards."""


def test_native_hpo_paths():
    from results_dashboard.catalog import classify

    for prefix in ("D/01", "D/Converted"):
        assert classify(prefix + "/Classifiers_Hyperparameters/Cache_Hyperparameter_Trials_a.csv") == ("hpo", "D" if prefix.endswith("Converted") else prefix, "csv")
