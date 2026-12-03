"""Regression tests for producer-backed scientific dashboards."""


def test_native_hpo_paths():
    from Dashboards.catalog import classify

    for prefix in ("D/01", "D/Converted"):
        assert classify(
            prefix + "/Classifiers_Hyperparameters/Cache_Hyperparameter_Trials_a.csv"
        ) == ("hpo", "D" if prefix.endswith("Converted") else prefix, "csv")


def test_descriptor_counts():
    import pandas as pd
    from Dashboards.normalization import normalize_frame, numeric_series

    frame = pd.DataFrame({"Number of Samples": ["2,369,649"], "label": ["1,000"]})
    normalized = normalize_frame(frame, "descriptor")
    assert numeric_series(normalized)["Number of Samples"].iloc[0] == 2369649
    assert normalized["label"].iloc[0] == "1,000"
    assert frame["Number of Samples"].iloc[0] == "2,369,649"


def test_statistics_manifest(tmp_path):
    import hashlib
    import pytest
    from Dashboards.provenance import verify_snapshot
    from Dashboards.readers import ArtifactError

    report = tmp_path / "report.csv"
    report.write_bytes(b"metric\n0.9\n")
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    manifest = tmp_path / "Manifest.csv"
    manifest.write_text(
        f"status,snapshot_started_utc,file,rows,sha256\ncomplete,2026-01-01,report.csv,1,{digest}\n"
    )
    assert len(verify_snapshot(tmp_path, "Manifest.csv")) == 1
    report.write_bytes(b"metric\n0.8\n")
    with pytest.raises(ArtifactError, match="digest"):
        verify_snapshot(tmp_path, "Manifest.csv")


def test_descriptor_distributions():
    import pandas as pd
    from Dashboards.research.descriptor import descriptor_analyses

    frame = pd.DataFrame(
        {
            "Dataset Name": ["a"],
            "Class Distribution": ["{Benign: 100 (80%), Attack: 25 (20%)}"],
        }
    )
    output = descriptor_analyses(frame)[0].frame
    assert output["count"].tolist() == [100, 25]
    assert output["percent"].tolist() == [80, 20]


def test_feature_selection_frequency_and_agreement():
    import pandas as pd
    from Dashboards.research.features import feature_analyses

    frame = pd.DataFrame({"top_features": ['["a", "b"]', '["b", "c"]']})
    frequency, overlap = feature_analyses(frame)
    assert frequency.frame.set_index("feature").loc["b", "frequency"] == 1
    assert overlap.frame.iloc[0].jaccard == 1 / 3


def test_extra_trees_cumulative_importance():
    import pandas as pd
    from Dashboards.research.extra_trees import extra_trees_analyses

    frame = pd.DataFrame(
        {
            "feature_name": ["a", "b"],
            "extra_trees_importance": [0.2, 0.8],
            "importance_rank": [2, 1],
            "selected": [False, True],
        }
    )
    assert extra_trees_analyses(frame)[1].frame.cumulative_importance.tolist() == [
        0.8,
        1.0,
    ]


def test_hpo_observed_best():
    import pandas as pd
    from Dashboards.research.hpo import hpo_analyses

    frame = pd.DataFrame(
        {
            "trial_hash": ["a", "b"],
            "model_name": ["RF", "RF"],
            "feature_set": ["full", "full"],
            "f1_score": [0.9, 0.7],
            "timestamp_full": ["2026-01-01", "2026-01-02"],
        }
    )
    assert hpo_analyses(frame)[0].frame.best_observed_f1.tolist() == [0.9, 0.9]


def test_pca_component_variance_is_not_inferred():
    import pandas as pd
    from Dashboards.research.pca import pca_analyses

    data = pd.DataFrame({"n_components": [2], "explained_variance": [0.9]})
    assert len(pca_analyses(data)) == 1
    assert (
        pca_analyses(pd.DataFrame(), {"explained_variance_ratio": [0.6, 0.3]})[
            1
        ].frame.cumulative_variance.iloc[-1]
        == 0.8999999999999999
    )


def test_wgangp_native_history_and_nested_quality():
    import pandas as pd
    from Dashboards.research.wgangp import wgangp_analyses

    history = {
        "steps": [1, 2],
        "loss_D": [2, 1],
        "loss_G": [3, 4],
        "gp": [1, 1],
        "D_real": [0, 0],
        "D_fake": [0, 0],
        "wasserstein": [0, 0],
    }
    assert (
        sum(item.chart == "line" for item in wgangp_analyses(pd.DataFrame(), history))
        == 6
    )
    quality = {"classes": [{"class": "Benign", "generated_rows": 12, "accepted": True}]}
    assert (
        wgangp_analyses(pd.DataFrame(), quality)[0].frame.generated_rows.iloc[0] == 12
    )


def test_canonical_observations_reject_duplicates():
    import json
    import pandas as pd
    from Dashboards.research.identity import canonical_observations

    row = {
        "cache_family": "a",
        "cache_identity": json.dumps(
            [
                "separate_files",
                "Original",
                "original_only",
                "0",
                "",
                "default",
                "Full Features",
                "RF",
            ]
        ),
        "experiment_run": "1",
        "dataset": "a",
        "execution_mode": "separate_files",
        "cv_method": "StratifiedKFold",
        "n_samples_test": "100",
        "weighted_f1_score": "0.9",
    }
    assert len(canonical_observations(pd.DataFrame([row]))) == 1
    assert canonical_observations(pd.DataFrame([row, row])) == []


def test_confusion_matrix_preserves_label_order():
    import pandas as pd
    from Dashboards.research.classification import classification_analyses

    frame = pd.DataFrame({"true_label": ["b", "a"], "a": [1, 9], "b": [8, 2]})
    result = classification_analyses(frame)[0]
    assert result.chart == "heatmap"
    assert list(result.frame.columns) == ["true_label", "b", "a"]


def test_pareto_retains_ties_and_excludes_dominated():
    from Dashboards.research.pareto import nondominated

    assert nondominated([1, 1, 1, 2, 3], [0.8, 0.8, 0.7, 0.8, 0.9]) == [
        True,
        True,
        False,
        False,
        True,
    ]


def test_ga_history_preserves_unequal_lengths():
    import pandas as pd
    from Dashboards.research.ga import ga_analyses

    charts = ga_analyses(
        pd.DataFrame(), {"history_data": {"best_f1": [0.8, 0.9], "diversity": [0.5]}}
    )
    assert [len(chart.frame) for chart in charts] == [2, 1]


def test_ga_fitness_database_read_only(tmp_path):
    import json
    import sqlite3
    from Dashboards.sqlite_reader import read_fitness

    path = tmp_path / "fitness-a.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE fitness(mask TEXT PRIMARY KEY, metrics TEXT)")
        connection.execute(
            "INSERT INTO fitness VALUES (?, ?)", ("101", json.dumps([0.5] * 12 + [2]))
        )
    before = path.read_bytes()
    rows, truncated = read_fitness(tmp_path, path.name)
    assert rows[0]["selected_count"] == 2 and not truncated
    assert path.read_bytes() == before


def test_metadata_atomic_failure_preserves_previous(tmp_path):
    from utils.dashboard_metadata import publish_metadata

    target = tmp_path / "sidecar.json"
    assert publish_metadata(target, {"value": 1})
    before = target.read_bytes()
    assert not publish_metadata(target, {"value": float("nan")})
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]


def test_holm_adjustment():
    from Dashboards.research.statistical import holm

    assert holm([0.01, 0.04, 0.03, None]) == [0.03, 0.06, 0.06, None]


def test_explicit_coverage_marks_pending_not_failed():
    import pandas as pd
    from Dashboards.research.coverage import coverage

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
    plan = [
        {
            "cache_family": "a",
            "cache_identity": identity,
            "experiment_run": run,
            "skip": run == 2,
        }
        for run in (1, 2)
    ]
    assert coverage(plan, pd.DataFrame()).status.tolist() == ["pending", "skipped"]


def test_latex_escapes_control_characters():
    import pandas as pd
    from Dashboards.research.exports import latex_table

    data = latex_table(pd.DataFrame({"metric_name": ["a&b"]})).decode()
    assert r"metric\_name" in data and r"a\&b" in data


def test_dashboard_configuration_validation(tmp_path):
    import pytest
    from Dashboards.configuration import load_config

    config = tmp_path / "dashboard.json"
    config.write_text(
        '{"theme":"dark","max_plot_rows":123,"hidden_pages":["Overview"]}'
    )
    settings = load_config(config)
    assert settings.max_plot_rows == 123
    assert settings.hidden_pages == ("Overview",)
    assert not hasattr(settings, "theme")
    config.write_text('{"max_plot_rows":0}')
    with pytest.raises(ValueError):
        load_config(config)


def test_conversion_reports_are_not_raw_data(tmp_path):
    import pandas as pd
    from Dashboards.catalog import classify
    from Dashboards.research.converter import conversion_analyses

    assert classify("D/Converted/a.conversion_meta.json") == ("converter", "D", "json")
    raw = {
        "schema_version": 1,
        "conversion_events": [
            {"format": "csv", "status": "success", "elapsed_time_s": 2}
        ],
    }
    assert (
        conversion_analyses(pd.DataFrame(), raw)[0].frame.recorded_events.iloc[0] == 1
    )


def test_cached_table_invalidates_replacement(tmp_path):
    from Dashboards.table_cache import cached_table

    file = tmp_path / "sample.csv"
    file.write_text("metric\n1\n")
    assert cached_table(tmp_path, file.name).rows == (("1",),)
    other = tmp_path / "other.csv"
    other.write_text("metric\n2\n")
    other.replace(file)
    assert cached_table(tmp_path, file.name).rows == (("2",),)


def test_incremental_index_detects_modified_added_and_removed_files(tmp_path):
    from Dashboards.incremental_index import discover_incremental

    root = tmp_path / "results"
    folder = root / "D" / "Stacking"
    folder.mkdir(parents=True)
    cache = tmp_path / "index"
    original = folder / "a.csv"
    original.write_text("a\n1\n")
    first = discover_incremental(root, cache)
    original.write_text("a\n12345\n")
    second = discover_incremental(root, cache)
    assert second.artifacts[0].size_bytes > first.artifacts[0].size_bytes
    original.unlink()
    (folder / "b.csv").write_text("b\n2\n")
    assert [item.path for item in discover_incremental(root, cache).artifacts] == [
        "D/Stacking/b.csv"
    ]
    assert list(cache.glob("*.json"))


def test_conversion_metadata_preserves_exception_and_output(tmp_path):
    import json
    import pandas as pd
    import pytest
    from utils.conversion_metadata import observed_conversion

    frame = pd.DataFrame({"a": [1]})
    destination = tmp_path / "data.csv"
    observed_conversion(
        lambda df, path: df.to_csv(path, index=False), frame, str(destination)
    )
    metadata = destination.with_name("data.csv.conversion_meta.json")
    assert (
        json.loads(metadata.read_text())["conversion_events"][0]["status"] == "success"
    )
    before = destination.read_bytes()

    def fail(df, path):
        raise RuntimeError("original failure")

    with pytest.raises(RuntimeError, match="original failure"):
        observed_conversion(fail, frame, str(destination))
    assert destination.read_bytes() == before
    assert (
        json.loads(metadata.read_text())["conversion_events"][0]["status"] == "failed"
    )


def test_representative_producer_fixtures_are_discoverable(tmp_path):
    from Dashboards.catalog import discover
    from Dashboards.fixtures import create_fixtures
    from Dashboards.profiles import PROFILES
    from Dashboards.readers import read_json, read_table
    from Dashboards.research.registry import analyze
    import pandas as pd

    create_fixtures(tmp_path)
    artifacts = discover(tmp_path).artifacts
    assert {item.producer for item in artifacts} == set(PROFILES)
    for item in artifacts:
        if item.kind == "csv":
            table = read_table(tmp_path, item.path)
            analyze(item.producer, pd.DataFrame(table.rows, columns=table.columns))
        elif item.kind == "json":
            analyze(item.producer, pd.DataFrame(), read_json(tmp_path, item.path))


def test_legacy_theme_is_ignored_without_writing_preferences(tmp_path):
    from Dashboards.configuration import DashboardConfig, load_config

    config = tmp_path / "dashboard.json"
    for theme in ("dark", "light", "auto"):
        original = '{"theme":"' + theme + '"}'
        config.write_text(original)
        assert load_config(config) == DashboardConfig()
        assert config.read_text() == original
    assert list(tmp_path.iterdir()) == [config]
