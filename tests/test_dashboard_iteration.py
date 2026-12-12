"""Regression coverage for scientific dashboard corrections."""

import pandas as pd
import pytest


def test_native_ga_feature_payload():
    from Dashboards.research.features import feature_sets

    frame = pd.DataFrame({"features_list": ["[TotPkts,TotBytes,SrcRate]"]})
    assert feature_sets(frame) == {"0": {"TotPkts", "TotBytes", "SrcRate"}}
    assert feature_sets(pd.DataFrame({"features_list": ["[a,{b}]"]})) == {}


def test_ranked_rows_are_not_independent_selections():
    from Dashboards.research.features import feature_sets

    frame = pd.DataFrame(
        {
            "feature_name": ["a", "b", "c"],
            "selected": [True, True, False],
            "best_features": ['["a","b"]'] * 3,
        }
    )
    assert list(feature_sets(frame).values()) == [{"a", "b"}]
    frame.loc[0, "best_features"] = '["c"]'
    assert not feature_sets(frame)


def test_nested_wgan_history_preserves_final_step():
    from Dashboards.research.wgangp import wgangp_analyses

    history = {"steps": list(range(50001)), "loss_D": [1] * 50001}
    analysis = wgangp_analyses(pd.DataFrame(), {"metrics_history": history})[0]
    assert len(analysis.frame) == 50001
    assert analysis.frame.steps.iloc[-1] == 50000


def test_cached_class_f1_has_no_invented_support():
    from Dashboards.research.classification import classification_analyses

    frame = pd.DataFrame({"per_class_f1_scores": ['[{"class_label":"Benign","f1_score":0.95}]']})
    data = classification_analyses(frame)[0].frame
    assert data["f1-score"].tolist() == [0.95]
    assert "support" not in data


def test_classification_invalid_domains_are_excluded():
    from Dashboards.research.classification import classification_analyses

    raw = {
        "Benign": {
            "precision": 1.5,
            "recall": -0.2,
            "f1-score": float("inf"),
            "support": -1,
        }
    }
    assert all(view.frame.empty for view in classification_analyses(pd.DataFrame(), raw))


def test_confusion_matrix_validates_units_and_finiteness():
    from Dashboards.research.classification import classification_analyses

    frame = pd.DataFrame({"true_label": ["a", "b"], "a": [0.8, 0.1], "b": [0.2, 0.9]})
    assert not classification_analyses(frame)
    assert classification_analyses(frame, {"matrix_kind": "normalized_true"})[0].chart == "heatmap"
    frame.loc[0, "a"] = float("inf")
    assert not classification_analyses(frame, {"matrix_kind": "normalized_true"})


def test_coverage_rejects_unrelated_families():
    import json
    from Dashboards.research.coverage import coverage

    identity = [
        "separate_files",
        "Original",
        "original_only",
        "0",
        "",
        "default",
        "Full Features",
        "RF",
    ]
    row = dict(
        cache_family="a",
        cache_identity=json.dumps(identity),
        experiment_run=1,
        dataset="a",
        execution_mode="separate_files",
        cv_method="StratifiedKFold",
        n_samples_test=100,
    )
    with pytest.raises(ValueError, match="outside"):
        coverage([dict(row, cache_family="b")], pd.DataFrame([row]))


def test_in_place_conversion_metadata():
    from Dashboards.catalog import classify

    assert classify("D/data.csv.conversion_meta.json") == ("converter", "D", "json")


def test_raw_generated_csv_is_not_a_result_table():
    from Dashboards.catalog import classify

    assert classify("D/Data_Augmentation/generated.csv") is None


def test_filtering_preserves_source_and_applies_all_dimensions():
    from Dashboards.research.filtering import select_observations

    frame = pd.DataFrame({"model": ["RF", "RF", "LR"], "run": [1, 2, 1]})
    assert len(select_observations(frame, {"model": ["RF"], "run": ["2"]})) == 1
    assert len(frame) == 3


def test_pareto_matches_brute_force():
    import random
    from Dashboards.research.pareto import nondominated

    rng = random.Random(42)
    for _ in range(50):
        cost = [rng.randrange(8) for _ in range(40)]
        quality = [rng.randrange(8) for _ in cost]
        expected = [
            not any(x <= a and y >= b and (x < a or y > b) for x, y in zip(cost, quality))
            for a, b in zip(cost, quality)
        ]
        assert nondominated(cost, quality) == expected


def test_pagination_and_sampling_preserve_endpoints():
    from Dashboards.research.pagination import page_slice, plot_sample

    frame = pd.DataFrame({"step": range(50001)})
    assert page_slice(frame, 51, 1000).step.tolist() == [50000]
    assert plot_sample(frame, 5).step.tolist() == [0, 12500, 25000, 37500, 50000]


def canonical_fixture():
    import json

    return pd.DataFrame(
        [
            dict(
                cache_family="f",
                cache_identity=json.dumps(
                    [
                        "separate_files",
                        "Original",
                        "original_only",
                        "0",
                        "",
                        "default",
                        "Full Features",
                        model,
                    ]
                ),
                experiment_run=run,
                dataset="d",
                execution_mode="separate_files",
                cv_method="StratifiedKFold",
                n_samples_test=100,
                model_name=model,
                weighted_f1_score=score,
                accuracy=score,
                elapsed_time_s=cost,
                macro_f1_score=score - 0.01,
            )
            for run in (1, 2, 3)
            for model, score, cost in (("RF", 0.9, 10), ("LR", 0.8, 5))
        ]
    )


def test_repeated_metrics_are_not_only_weighted_f1():
    from Dashboards.research.repeated import repeated_analyses

    views = repeated_analyses(canonical_fixture())
    accuracy = next(view for view in views if view.title.endswith("— accuracy"))
    assert accuracy.frame["Sample Count"].tolist() == [3, 3]
    assert accuracy.frame.Mean.tolist() == pytest.approx([0.9, 0.8])


def test_repeated_pareto_requires_matched_runs():
    from Dashboards.research.repeated_pareto import repeated_pareto_analyses

    frame = canonical_fixture()
    assert repeated_pareto_analyses(frame)[0].frame.pareto_optimal.tolist() == [
        True,
        True,
    ]
    assert not repeated_pareto_analyses(frame.iloc[:-1])


def test_raw_matrix_class_failure_counts():
    from Dashboards.research.classification import classification_analyses

    frame = pd.DataFrame({"true_label": ["a", "b"], "a": [8, 3], "b": [2, 7]})
    report = classification_analyses(frame)[1].frame
    assert report.false_negatives.tolist() == [2, 3]
    assert report.false_positives.tolist() == [3, 2]


def test_native_automl_configuration_discovery_and_composition():
    from Dashboards.catalog import classify
    from Dashboards.research.automl import automl_analyses

    assert classify("D/Feature_Analysis/AutoML/AutoML_Results.csv") == (
        "stacking",
        "D",
        "csv",
    )
    classified = classify("D/Stacking/AutoML_best_config.json")
    assert classified is not None
    assert classified[2] == "json"
    config = {"best_stacking_config": {"base_learners": ["RF", "LR"], "meta_learner": "RF"}}
    assert automl_analyses(pd.DataFrame(), config)[0].frame.base_learner.tolist() == [
        "RF",
        "LR",
    ]


def test_explainability_compares_ranks_not_raw_scales():
    from Dashboards.research.explainability import explainability_analyses

    frame = pd.DataFrame(
        {
            "feature": ["a", "b", "c"],
            "shap_importance": [1, 2, 3],
            "model_importance": [30, 20, 10],
        }
    )
    result = explainability_analyses(frame)[-1].frame
    assert result.loc[0, "model_importance"] == -1


def test_descriptor_compatibility_counts():
    from Dashboards.research.dataset_compatibility import compatibility_analyses
    from Dashboards.catalog import classify

    frame = pd.DataFrame(
        {
            "Dataset A": ["a"],
            "Dataset B": ["b"],
            "N Common Features": [4],
            "N Extra Features in A": [2],
            "N Extra Features in B": [2],
        }
    )
    data = compatibility_analyses(frame)[0].frame
    assert data.jaccard.iloc[0] == 0.5 and data.union_features.iloc[0] == 8
    classified = classify("D/Cross_description.csv")
    assert classified is not None
    assert classified[0] == "descriptor"


def test_pca_loading_schema_and_coefficients():
    from Dashboards.research.pca_loadings import loading_analyses

    raw = {
        "feature_names": ["a", "b"],
        "component_coefficients": [[0.6, 0.8]],
        "n_components": 1,
    }
    views = loading_analyses(pd.DataFrame(), raw)
    assert views[0].chart == "matrix"
    assert views[1].frame.squared_contribution.sum() == pytest.approx(1)
    assert not loading_analyses(pd.DataFrame(), dict(raw, feature_names=["a"]))


def test_hpo_parameter_association_requires_replication():
    from Dashboards.research.parameter_importance import parameter_effects

    table = pd.DataFrame(
        {
            "parameter": ["p"] * 4,
            "value": ["a", "a", "b", "b"],
            "f1_score": [0.2, 0.2, 0.9, 0.9],
        }
    )
    assert parameter_effects(table).eta_squared.iloc[0] == pytest.approx(1)
    assert parameter_effects(table.iloc[:-1]).empty


def test_conversion_history_retains_independent_attempts(tmp_path):
    from utils.conversion_metadata import observed_conversion

    frame = pd.DataFrame({"a": [1]})
    path = tmp_path / "data.csv"
    for _ in range(2):
        observed_conversion(lambda data, target: data.to_csv(target, index=False), frame, path)
    assert len(list(tmp_path.glob("data.csv.*.conversion_meta.json"))) == 2


def test_plan_records_reuse_runtime_identity_builder():
    from utils.stacking.dashboard_plan import plan_records

    def builder(mode, source, experiment, ratio, attacks, feature, classifier, optimized):
        return (
            mode,
            source,
            experiment,
            str(ratio or 0),
            "None",
            "optimized" if optimized else "default",
            feature,
            classifier,
        )

    rows = plan_records(
        [("Full Features", False, None, "RF")],
        [("GA Features", True, 0.25, "LR")],
        "family.csv",
        2,
        "combined_files",
        None,
        builder,
    )
    assert rows[0]["cache_identity"][1] == "Original Combined Files"
    assert rows[1]["cache_identity"][1] == "TrainingAugmented@25%_CombinedFiles"
    assert rows[1]["skip"] and rows[1]["experiment_run"] == 2


def test_runtime_plan_scope_must_match_observation_root():
    from Dashboards.research.runtime_coverage import runtime_coverage

    frame = canonical_fixture()
    records = [
        {
            "cache_family": "f",
            "experiment_run": 1,
            "cache_identity": __import__("json").loads(frame.cache_identity.iloc[0]),
        }
    ]
    plan = {
        "schema_version": 1,
        "plan_kind": "runtime_stacking_plan",
        "cache_family": "f",
        "experiment_run": 1,
        "execution_mode": "separate_files",
        "records": records,
    }
    plan_path = "D/Stacking/Dashboard_Plans/p.plan_meta.json"
    assert runtime_coverage(
        plan, frame, plan_path, "D/Stacking/Statistics/Within_Runs/Observations.csv"
    ).status.tolist() == ["completed"]
    with pytest.raises(ValueError, match="different source roots"):
        runtime_coverage(
            plan,
            frame,
            plan_path,
            "Other/Stacking/Statistics/Within_Runs/Observations.csv",
        )


def test_native_wgan_quality_flags_and_recovery():
    from Dashboards.research.wgan_quality import quality_analyses

    raw = {
        "classes": [
            {
                "class": "a",
                "quality_flags": ["joint_correlation_mismatch"],
                "joint_correlation_absolute_difference_mean": 0.5,
                "effective_correlation_difference_limit": 0.3,
            }
        ],
        "generation_quality_recovery": {"attempts": [{"round": 1}], "repairs": []},
    }
    views = quality_analyses(pd.DataFrame(), raw)
    assert views[0].frame.flag.tolist() == ["joint_correlation_mismatch"]
    assert views[1].frame.value.tolist() == [0.5, 0.3]
    assert any(view.title.endswith("attempts") for view in views)


def test_native_wgan_distribution_diagnostics_keep_class_and_feature_labels():
    from Dashboards.research.wgan_quality import quality_analyses

    raw = {
        "classes": [
            {
                "class": "rare",
                "distribution_diagnostics": {
                    "schema_version": 1,
                    "features": [{"feature": "Duration", "wasserstein": 2.0}],
                    "joint": {"exact_reference_match_fraction": 0.125, "pearson": {"mean_absolute_difference": 0.2}},
                },
            },
            {"class": "legacy"},
        ]
    }
    marginal, joint = quality_analyses(pd.DataFrame(), raw)
    assert marginal.frame.to_dict("records") == [{"class": "rare", "feature": "Duration", "wasserstein": 2.0}]
    assert joint.frame["exact_reference_match_fraction"].tolist() == [0.125]
    assert joint.frame["pearson.mean_absolute_difference"].tolist() == [0.2]


def test_rfe_rank_stability_collapses_duplicate_context_rows():
    from Dashboards.research.ranking_stability import ranking_stability_analyses

    frame = pd.DataFrame(
        {
            "dataset": ["a"] * 3,
            "timestamp": ["t1", "t1", "t2"],
            "rfe_ranking": ['{"x":1,"y":2,"z":3}'] * 2 + ['{"x":3,"y":2,"z":1}'],
        }
    )
    data = ranking_stability_analyses(frame)[0].frame
    assert len(data) == 1 and data.spearman.iloc[0] == -1


def test_pair_budget_counts_cohorts(monkeypatch):
    from Dashboards.research import pair_budget

    monkeypatch.setattr(pair_budget.stats, "factor_key", lambda row, dimension: row)
    monkeypatch.setattr(pair_budget.stats, "matched_pairs", lambda rows, dimension: ["exact"])
    assert pair_budget.bounded_pairs(list(range(2400)), "Classifiers", limit=1) == ["exact"]
    assert pair_budget.bounded_pairs([1] * 2400, "Classifiers") is None


def test_paired_metric_and_rank_biserial():
    from Dashboards.research.statistical import paired_tests

    rows = [{"experiment_run": i, "delta_accuracy": delta} for i, delta in enumerate([0.1, 0.2, -0.05], 1)]
    result = paired_tests(rows, "accuracy")
    assert result.iloc[0].metric == "accuracy"
    assert result.iloc[0].rank_biserial == pytest.approx(2 / 3)


def test_friedman_requires_identical_complete_runs(monkeypatch):
    from Dashboards.research import friedman

    rows = [
        {"experiment_run": run, "classifier": name, "weighted_f1_score": value}
        for run in (1, 2, 3)
        for name, value in (("A", 0.2), ("B", 0.4), ("C", 0.8))
    ]
    monkeypatch.setattr(friedman, "canonical_observations", lambda frame: rows)
    monkeypatch.setattr(
        friedman.stats,
        "factor_key",
        lambda row, dimension: (row["experiment_run"], "cohort"),
    )
    monkeypatch.setattr(friedman.stats, "level", lambda row, dimension: row["classifier"])
    output = friedman.friedman_analyses(pd.DataFrame())
    assert len(output) == 3
    assert output[0].frame.mean_rank.tolist() == [3, 2, 1]
    assert output[1].chart == "critical_difference"
    rows.pop()
    assert friedman.friedman_analyses(pd.DataFrame()) == []


def test_hardware_and_transfer_require_explicit_evidence(monkeypatch):
    from Dashboards.research import source_comparisons as source

    row = {
        "dataset": "A",
        "dataset_scope": "A",
        "source_artifact": "a.csv",
        "weighted_f1_score": 0.9,
        "elapsed_time_s": 1,
        "Hardware": '{"cpu_model":"CPU","cores":2,"ram_gb":4,"os":"OS"}',
    }
    monkeypatch.setattr(source, "canonical_observations", lambda frame: [row])
    names = [item.title for item in source.source_analyses([pd.DataFrame()])]
    assert "Recorded hardware and runtime" in names
    assert not any("transfer" in name.lower() for name in names)
    row.update(train_dataset="A", test_dataset="B", evaluation_protocol="held-out transfer")
    assert any("transfer" in item.title.lower() for item in source.source_analyses([pd.DataFrame()]))


def test_full_summary_includes_rows_beyond_preview():
    from Dashboards.research.full_summary import full_metric_summary

    result = full_metric_summary(b"value\n" + b"1\n" * 50000 + b"50002\n", "D/Stacking/result.csv", "value")
    assert result["rows"] == 50001
    assert result["maximum"] == 50002
    assert result["mean"] == pytest.approx(2)


def test_conversion_history_deduplicates_latest_and_history():
    from Dashboards.research.conversion_history import history_analyses

    event = {"event_id": "a", "format": "csv", "status": "success", "elapsed_time_s": 2}
    doc = {"schema_version": 1, "conversion_events": [event]}
    result = history_analyses([doc, doc])
    assert result[0].frame.recorded_events.tolist() == [1]


def test_native_fixture_feature_and_class_data(tmp_path):
    from Dashboards.fixtures import create_fixtures
    from Dashboards.research.features import feature_sets
    from Dashboards.research.classification import classification_analyses

    create_fixtures(tmp_path)
    ga = pd.read_csv(next(tmp_path.rglob("GA_Results.csv")))
    extra = pd.read_csv(next(tmp_path.rglob("ranking.csv")))
    stack = pd.read_csv(next(tmp_path.rglob("Results_Run_1.csv")))
    assert list(feature_sets(ga).values()) == [{"a", "b"}]
    assert len(feature_sets(extra)) == 1
    assert not classification_analyses(stack)[0].frame.empty


def test_native_cached_report_defaults_to_classification():
    from Dashboards.research.registry import analysis_providers

    providers = analysis_providers("stacking", pd.DataFrame({"per_class_f1_scores": []}))
    assert providers[0].__name__ == "classification_analyses"


def test_boolean_is_not_a_classification_metric():
    from Dashboards.research.metric_validation import valid_metric

    _, mask = valid_metric(pd.Series([True, False, 0.5]))
    assert mask.tolist() == [False, False, True]


def test_archive_audit_reports_json_and_more_than_three_csv(tmp_path):
    import zipfile
    from Dashboards.audit import audit_archive
    from Dashboards.fixtures import create_fixtures

    path = tmp_path / "results.zip"
    create_fixtures(tmp_path)
    cache = tmp_path / "Example/Stacking/Cache_Results/Results_Run_1.csv"
    with zipfile.ZipFile(path, "w") as archive:
        for i in range(4):
            archive.write(cache, f"D/Stacking/Cache_Results/{i}_Run_1.csv")
        archive.writestr("D/Stacking/model_meta.json", "{}")
    result = audit_archive(path)
    assert result["validated_csv_samples"] == {"stacking": 4}
    assert result["coverage"]["stacking/csv/syntax-validated"] == 4
    assert result["coverage"]["stacking/json/syntax-validated"] == 1


def test_explicit_selector_context_is_not_classifier_evaluation_count():
    from Dashboards.research.features import feature_sets

    data = pd.DataFrame(
        [{"dataset": "d", "timestamp": "t", "top_features": '["a"]', "model": model} for model in ("RF", "LR")]
    )
    assert len(feature_sets(data)) == 1
    data.loc[1, "top_features"] = '["b"]'
    assert feature_sets(data) == {}


def test_duplicate_cached_class_labels_are_not_independent_metrics():
    from Dashboards.research.classification import classification_analyses

    raw = [{"class_label": "A", "f1_score": 0.9}, {"class_label": "A", "f1_score": 0.8}]
    assert classification_analyses(pd.DataFrame(), raw)[0].frame.empty
