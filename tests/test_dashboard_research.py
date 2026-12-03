"""Regression tests for producer-backed scientific dashboards."""


def test_native_hpo_paths():
    from results_dashboard.catalog import classify

    for prefix in ("D/01", "D/Converted"):
        assert classify(prefix + "/Classifiers_Hyperparameters/Cache_Hyperparameter_Trials_a.csv") == ("hpo", "D" if prefix.endswith("Converted") else prefix, "csv")


def test_descriptor_counts():
    import pandas as pd
    from results_dashboard.normalization import normalize_frame, numeric_series

    frame = pd.DataFrame({"Number of Samples": ["2,369,649"], "label": ["1,000"]})
    normalized = normalize_frame(frame, "descriptor")
    assert numeric_series(normalized)["Number of Samples"].iloc[0] == 2369649
    assert normalized["label"].iloc[0] == "1,000"
    assert frame["Number of Samples"].iloc[0] == "2,369,649"
