"""Native producer contracts and scientific regression probes."""

from pathlib import Path

import pandas as pd
import pytest


def test_native_observation_scope():
    from Dashboards.research.runtime_coverage import same_plan_scope

    plan = "D/Stacking/Dashboard_Plans/a.plan_meta.json"
    assert same_plan_scope(plan, "D/Stacking/Statistics/Within_Runs/Observations.csv")
    assert not same_plan_scope(plan, "D/Stacking/Statistics/Observations.csv")
    assert not same_plan_scope(
        plan, "Other/Stacking/Statistics/Within_Runs/Observations.csv"
    )


def test_runtime_scope_rejects_unknown_family():
    from Dashboards.research.runtime_coverage import runtime_coverage

    identity = [
        "separate_files",
        "Original",
        "original_only",
        "0",
        "None",
        "default",
        "Full Features",
        "RF",
    ]
    plan = dict(
        schema_version=1,
        plan_kind="runtime_stacking_plan",
        cache_family="unknown",
        experiment_run=1,
        execution_mode="separate_files",
        records=[
            dict(cache_family="unknown", experiment_run=1, cache_identity=identity)
        ],
    )
    frame = pd.DataFrame([dict(cache_family="known", execution_mode="separate_files")])
    with pytest.raises(ValueError, match="scope"):
        runtime_coverage(
            plan,
            frame,
            "D/Stacking/Dashboard_Plans/a.plan_meta.json",
            "D/Stacking/Statistics/Within_Runs/Observations.csv",
        )


def test_hardware_native_string():
    from Dashboards.research.hardware import normalize_hardware

    assert normalize_hardware("CPU | Cores: 12 | RAM: 62.5 GB | OS: Linux") == {
        "cpu_model": "CPU",
        "cores": 12,
        "ram_gb": 62.5,
        "os": "Linux",
    }
    assert normalize_hardware("CPU | Cores: 0 | RAM: 62 GB | OS: Linux") == {}


def test_explainability_separate_root(tmp_path):
    from Dashboards.catalog import discover
    from Dashboards.discovery_roots import combined_inventory
    from pathlib import Path

    results = tmp_path / "Datasets"
    results.mkdir()
    explain = tmp_path / "Custom"
    artifact = explain / "combined_files/D/Run_1/Full/RF/D_RF_combined_importance.csv"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("feature,shap_importance\na,0.1\n")
    root, inventory = combined_inventory(
        results, explain, lambda path: discover(Path(path))
    )
    assert root == tmp_path
    assert inventory.artifacts[0].dataset == "D"
    assert (root / inventory.artifacts[0].path) == artifact


def test_cached_class_scores_not_stacked():
    from Dashboards.research.classification import classification_analyses

    frame = pd.DataFrame(
        {
            "per_class_f1_scores": [
                '[{"class_label":"a","f1_score":0.9}]',
                '[{"class_label":"a","f1_score":0.8}]',
            ]
        }
    )
    assert classification_analyses(frame)[0].chart == "scatter"


def test_ranking_context_remains_complete():
    from Dashboards.research.filtering import scientific_frame

    frame = pd.DataFrame({"feature_name": ["a", "b"], "importance_rank": [1, 2]})
    assert scientific_frame(frame, frame.iloc[:1]) is frame
    ordinary = pd.DataFrame({"accuracy": [0.8, 0.9]})
    assert len(scientific_frame(ordinary, ordinary.iloc[:1])) == 1


def test_metric_domains_across_explorers():
    from Dashboards.research.full_summary import full_metric_summary
    from Dashboards.normalization import numeric_series

    result = full_metric_summary(
        b"weighted_f1_score\n0.8\n1.5\n-0.2\n", "results.csv", "weighted_f1_score"
    )
    assert result["valid"] == 1 and result["mean"] == 0.8
    assert (
        numeric_series(pd.DataFrame({"accuracy": [0.8, 1.5, -0.2]}))["accuracy"].count()
        == 1
    )


def test_canonical_identity_consistency():
    from Dashboards.research.identity import consistent_identity

    key = [
        "separate_files",
        "Original",
        "original_only",
        "0.0",
        "None",
        "default",
        "Full Features",
        "RF",
    ]
    assert consistent_identity(
        {"execution_mode": "separate_files", "augmentation_ratio": "0"}, key
    )
    assert not consistent_identity({"execution_mode": "combined_files"}, key)
    assert not consistent_identity({"model_name": "LR"}, key)


def test_importance_rejects_invalid_domains():
    from Dashboards.research.extra_trees import extra_trees_analyses

    frame = pd.DataFrame(
        {
            "feature_name": ["a", "b"],
            "importance_rank": [1, 2],
            "selected": [True, False],
            "extra_trees_importance": [0.5, float("inf")],
        }
    )
    assert not extra_trees_analyses(frame)
    frame.loc[1, "extra_trees_importance"] = 0.5
    assert extra_trees_analyses(frame)
    frame.loc[1, "importance_rank"] = 1
    assert not extra_trees_analyses(frame)


def test_boolean_confusion_counts_rejected():
    from Dashboards.research.classification import classification_analyses

    frame = pd.DataFrame(
        {"true_label": ["a", "b"], "a": [True, False], "b": [False, True]}
    )
    assert not classification_analyses(frame)


def test_native_provider_priority():
    from Dashboards.research.registry import analysis_providers

    assert (
        analysis_providers(
            "stacking", pd.DataFrame({"classifier_type": ["AutoML Base"]})
        )[0].__name__
        == "automl_analyses"
    )
    assert (
        analysis_providers(
            "stacking", pd.DataFrame({"feature": ["a"], "shap_importance": [0.2]})
        )[0].__name__
        == "explainability_analyses"
    )


def test_native_hyperparameter_labels():
    from Dashboards.research.identity import consistent_identity

    identity = [
        "separate_files",
        "Original",
        "original_only",
        "0.0",
        "None",
        "optimized",
        "Full Features",
        "RF",
    ]
    assert consistent_identity(
        {
            "hyperparameter_mode": "Optimized Hyperparameters",
            "attack_types_combined": "[]",
        },
        identity,
    )
    assert not consistent_identity(
        {"hyperparameter_mode": "Default Hyperparameters"}, identity
    )


def test_unknown_stacking_csv_is_not_scientific(tmp_path):
    from Dashboards.catalog import discover

    path = tmp_path / "D/Stacking/anything.csv"
    path.parent.mkdir(parents=True)
    path.write_text("foo,bar\n1,2\n")
    assert discover(tmp_path).artifacts[0].kind == "unrecognized_csv"
    path.write_text("accuracy\n0.9\n")
    assert discover(tmp_path).artifacts[0].kind == "csv"


def test_full_cohort_summary_exceeds_preview():
    from Dashboards.research.full_summary import grouped_full_summary

    content = b"model,weighted_f1_score\n" + b"RF,0.8\n" * 50001 + b"LR,0.5\nLR,1.5\n"
    result = grouped_full_summary(
        content, "report.csv", "weighted_f1_score", group_by=["model"]
    )
    assert result[0]["valid"] == 50001
    assert result[1]["mean"] == 0.5 and result[1]["missing_or_invalid"] == 1
    with pytest.raises(ValueError, match="budget"):
        grouped_full_summary(
            content, "report.csv", "weighted_f1_score", group_by=["model"], max_groups=1
        )


def test_pca_subspace_rotation_and_feature_reordering():
    from Dashboards.research.pca_stability import stability_analyses

    a = {
        "feature_names": ["a", "b", "c"],
        "component_coefficients": [[1, 0, 0], [0, 1, 0]],
    }
    b = {
        "feature_names": ["b", "c", "a"],
        "component_coefficients": [[-1, 0, 0], [0, 0, 1]],
    }
    result = stability_analyses({"a": a, "b": b})[0].frame
    assert result.principal_angle_degrees.max() < 1e-5


def test_native_memory_watcher_discovery_and_telemetry(tmp_path):
    import json
    from Dashboards.catalog import discover
    from Dashboards.discovery_roots import combined_inventory
    from Dashboards.research.watcher import watcher_analyses

    results = tmp_path / "Datasets"
    results.mkdir()
    root = tmp_path / "custom-logs"
    root.mkdir()
    sample = {
        "timestamp": "2026-12-03T00:00:00Z",
        "target_cpu_percent": 250,
        "target_rss_bytes": 1024,
        "phase_metadata": {"phase": "before_classifier_fit"},
    }
    file = root / "memory_samples.jsonl"
    file.write_text(json.dumps(sample) + "\n")
    common, inventory = combined_inventory(
        results, None, lambda path: discover(Path(path)), root
    )
    assert common == tmp_path and inventory.artifacts[0].kind == "jsonl"
    result = watcher_analyses(file.read_bytes(), file.name)
    assert next(
        a for a in result if a.title.endswith("target_cpu_percent")
    ).frame.target_cpu_percent.tolist() == [250.0]


def test_conversion_integrity_native_csv(tmp_path):
    from utils.conversion_metadata import observed_conversion
    import json

    frame = pd.DataFrame({"feature": [1, 2], "label": ["a", "b"]})
    output = tmp_path / "sample.csv"
    observed_conversion(
        lambda data, path: data.to_csv(path, index=False), frame, output
    )
    event = json.loads((tmp_path / "sample.csv.conversion_meta.json").read_text())[
        "conversion_events"
    ][0]
    assert event["output_verification"] == "csv_verified" and event["output_rows"] == 2
    assert event["rows_preserved_after_cleaning"] and event["column_names_preserved"]
    assert len(event["output_sha256"]) == 64


def test_ga_population_snapshot_preserves_ties_and_members():
    from types import SimpleNamespace
    from utils.ga_dashboard import population_snapshot

    class Member(list):
        pass

    members = []
    for mask, score in [([1, 0], 0.8), ([0, 1], 0.8), ([1, 1], 0.7)]:
        member = Member(mask)
        member.fitness = SimpleNamespace(valid=True, values=(score, -sum(mask)))
        members.append(member)
    result = population_snapshot(members, {"computed_unique_masks": 2})
    assert result["feature_selection_counts"] == [2, 2]
    assert [row["pareto_optimal"] for row in result["members"]] == [True, True, False]
    assert [list(member) for member in members] == [[1, 0], [0, 1], [1, 1]]


def test_wgan_correlation_matrices_preserve_collapse_convention():
    from Dashboards.research.wgan_correlations import correlation_analyses

    raw = {
        "classes": [
            {
                "class": "A",
                "correlation_matrices": {
                    "features": ["a", "b"],
                    "reference": [[1, 0.5], [0.5, 1]],
                    "generated_diagnostic": [[1, 0], [0, 0]],
                },
            }
        ]
    }
    result = correlation_analyses(pd.DataFrame(), raw)
    assert len(result) == 3 and result[-1].frame.b.tolist() == [0.5, 1.0]


def test_hpo_trial_observation_preserves_legacy_mapping(tmp_path):
    import json
    import pickle
    from utils.hpo_dashboard import ObservedMetrics, publish_trial_observation

    metrics = pickle.loads(
        pickle.dumps(ObservedMetrics({"f1_score": 0.0}, "memory_failure"))
    )
    assert (
        dict(metrics) == {"f1_score": 0.0}
        and metrics.evaluation_state == "memory_failure"
    )
    assert publish_trial_observation(
        tmp_path / "partial.csv", {"trial_hash": "trial", "f1_score": 0.0}, metrics
    )
    event = json.loads(next((tmp_path / "Dashboard_Trials").glob("*.json")).read_text())
    assert event["evaluation_state"] == "memory_failure" and event["f1_score"] == 0.0


def test_metric_relationships_respects_domain_and_confidence():
    from Dashboards.research.metric_relationships import metric_relationships

    frame = pd.DataFrame(
        {"accuracy": [0.2, 0.4, 0.6, 1.5], "weighted_f1_score": [0.1, 0.3, 0.5, 0.7]}
    )
    result = metric_relationships(frame, ["accuracy", "weighted_f1_score"], 0.90)
    assert result[0].frame.observations.tolist() == [3, 4]
    assert result[1].frame.iloc[0].pair_count == 3
    assert result[1].frame.iloc[0].spearman == 1


def test_cache_event_native_scope(tmp_path):
    from types import SimpleNamespace
    from utils.stacking.dashboard_events import publish_cache_event
    from Dashboards.catalog import discover
    from Dashboards.research.lifecycle import lifecycle_analyses
    import json

    cache = tmp_path / "D" / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    runtime = SimpleNamespace(
        get_current_experiment_run=lambda config: 1,
        get_cache_file_path=lambda reference, config: str(cache / "data_Run_1.csv"),
    )
    identity = [
        "separate_files",
        "Original",
        "original_only",
        "0",
        "None",
        "default",
        "full",
        "RF",
    ]
    assert publish_cache_event(
        runtime, "data.csv", {}, identity, "persistence_verified"
    )
    artifact = discover(tmp_path).artifacts[0]
    assert artifact.path.endswith(".lifecycle_meta.json")
    event = json.loads((tmp_path / artifact.path).read_text())
    assert lifecycle_analyses(pd.DataFrame(), event)[0].frame.state.tolist() == [
        "persistence_verified"
    ]


def test_telemetry_collection_keeps_repeated_generation_events():
    from Dashboards.research.telemetry_collection import telemetry_collection

    a = {
        "schema_version": 1,
        "event_id": "a",
        "generation": 1,
        "state_id": "s",
        "population_count": 2,
        "members": [],
    }
    b = {**a, "event_id": "b"}
    assert len(telemetry_collection({"a": a, "b": b}, "ga")[0].frame) == 2
    with pytest.raises(ValueError, match="duplicate"):
        telemetry_collection({"a": a, "b": a}, "ga")


def test_hpo_missing_objective_is_not_completed():
    from utils.hpo_dashboard import evaluated_metrics

    assert (
        evaluated_metrics({"f1_score": None}, 10, 10).evaluation_state
        == "objective_unavailable"
    )
    assert evaluated_metrics({"f1_score": 0.0}, 10, 10).evaluation_state == "completed"
    assert (
        evaluated_metrics({"f1_score": 0.0}, 9, 10).evaluation_state == "partial_folds"
    )


def test_hpo_grid_scheduling_counts(tmp_path):
    from utils.hpo_dashboard import publish_search_plan
    from Dashboards.research.hpo_states import trial_state_analyses
    import json

    assert publish_search_plan(
        tmp_path / "partial.csv", "RF", "full", "D", {"depth": [1, 2, 3]}, 3, 1, 1, 1
    )
    raw = json.loads(next((tmp_path / "Dashboard_Trials").glob("*.json")).read_text())
    assert trial_state_analyses(pd.DataFrame(), raw)[0].frame.combinations.tolist() == [
        1,
        1,
        1,
    ]


def test_real_explainability_report_export_and_discovery(tmp_path):
    import os
    from types import SimpleNamespace
    import numpy as np
    from utils.stacking.explainability_pipeline import (
        generate_combined_importance_report,
    )
    from Dashboards.catalog import discover
    from Dashboards.discovery_roots import combined_inventory
    from Dashboards.readers import read_table
    from Dashboards.research.registry import analysis_providers
    from Dashboards.research.explainability import explainability_analyses

    results = tmp_path / "Datasets"
    results.mkdir()
    explain = tmp_path / "Explainability"
    output = explain / "combined_files/D/Run_1/Full/RF"
    runtime = SimpleNamespace(
        CONFIG={},
        verbose_output=lambda *args, **kwargs: None,
        BackgroundColors=SimpleNamespace(GREEN="", CYAN="", YELLOW=""),
        Style=SimpleNamespace(RESET_ALL=""),
        os=os,
        np=np,
        pd=pd,
        generate_csv_and_image=lambda frame, path, **kwargs: frame.to_csv(
            path, index=False
        ),
    )
    path = generate_combined_importance_report(
        {"shap_importance": {"a": 0.8, "b": 0.2}},
        None,
        None,
        None,
        ["a", "b"],
        str(output),
        "RF",
        "D",
        _runtime=runtime,
    )
    assert Path(path).is_file()
    root, inventory = combined_inventory(
        results, explain, lambda value: discover(Path(value))
    )
    artifact = next(
        item
        for item in inventory.artifacts
        if item.path.endswith("_combined_importance.csv")
    )
    table = read_table(root, artifact.path)
    frame = pd.DataFrame(table.rows, columns=table.columns)
    assert analysis_providers("stacking", frame)[0] == explainability_analyses
    assert explainability_analyses(frame)
