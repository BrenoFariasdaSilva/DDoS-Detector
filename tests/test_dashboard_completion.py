"""Regression tests for remaining scientific analytics."""


def test_verified_manifest_never_returns_unchecked_bytes(monkeypatch, tmp_path):
    import Dashboards.provenance as provenance
    import pytest

    values = iter([b"first", b"replacement"])
    monkeypatch.setattr(provenance, "read_bytes", lambda *args: next(values))
    monkeypatch.setattr(provenance, "verify_snapshot", lambda *args, **kwargs: [])
    with pytest.raises(ValueError, match="Manifest changed"):
        provenance.verified_member(tmp_path, "Manifest.csv", "Manifest.csv")


def test_hpo_boolean_and_known_domains():
    import pandas as pd
    from Dashboards.research.hpo import hpo_analyses
    from Dashboards.research.metric_validation import metric_number

    frame = pd.DataFrame(
        {
            "trial_hash": ["a", "b"],
            "model_name": ["RF"] * 2,
            "feature_set": ["full"] * 2,
            "f1_score": [True, 0.0],
            "timestamp_full": ["2026-01-01", "2026-01-02"],
        }
    )
    result = hpo_analyses(frame)
    assert result[0].frame.f1_score.tolist() == [0.0]
    assert metric_number("macro_recall", 1.01) is None
    assert metric_number("batch_seconds", -1) is None
    assert metric_number("selected_count", 1.5) is None


def test_complete_observation_snapshot_cache_isolated(monkeypatch):
    import csv
    import io
    import json
    from Dashboards.research import observation_snapshot as snapshot

    stream = io.StringIO()
    keys = [
        "cache_family",
        "cache_identity",
        "experiment_run",
        "dataset",
        "execution_mode",
        "cv_method",
        "n_samples_test",
    ]
    writer = csv.writer(stream)
    writer.writerow(keys)
    identity = json.dumps(
        [
            "combined_files",
            "original",
            "original_only",
            "0",
            "None",
            "default",
            "full",
            "RF",
        ]
    )
    writer.writerow(["family", identity, 1, "D", "combined_files", "cv", 10])
    content = stream.getvalue().encode()
    snapshot._cached_canonical_bytes.cache_clear()
    first = snapshot.complete_observation_frame(content, "Observations.csv")
    first.loc[0, "dataset"] = "changed"
    assert snapshot.complete_observation_frame(
        content, "Observations.csv"
    ).dataset.tolist() == ["D"]
    assert snapshot._cached_canonical_bytes.cache_info().hits == 1
    monkeypatch.setattr(snapshot, "MAX_OBSERVATIONS", 1)
    snapshot._cached_canonical_bytes.cache_clear()
    writer.writerow(["family", identity, 2, "D", "combined_files", "cv", 10])
    import pytest

    with pytest.raises(ValueError, match="row budget"):
        snapshot.complete_observation_frame(
            stream.getvalue().encode(), "Observations.csv"
        )


def test_native_automl_export_through_discovery(tmp_path):
    from types import SimpleNamespace
    import os
    from pathlib import Path
    from datetime import timedelta
    import pandas as pd
    from utils.stacking.automl_pipeline import export_automl_search_history
    from Dashboards.catalog import discover
    from Dashboards.readers import read_table
    from Dashboards.research.registry import analysis_providers
    from Dashboards.research.automl import automl_analyses

    target = tmp_path / "D/Stacking/AutoML"
    runtime = SimpleNamespace(
        CONFIG={},
        get_stacking_output_dir=lambda *args: str(target.parent),
        validate_output_path=lambda *args: None,
        Path=Path,
        os=os,
        pd=pd,
        generate_csv_and_image=lambda frame, path, **kwargs: frame.to_csv(
            path, index=False
        ),
        BackgroundColors=SimpleNamespace(GREEN="", RED="", YELLOW="", CYAN=""),
        Style=SimpleNamespace(RESET_ALL=""),
    )
    trials = [
        SimpleNamespace(
            number=i,
            value=value,
            state=SimpleNamespace(name=state),
            duration=timedelta(seconds=2),
            params={"model_name": "RF"},
        )
        for i, (value, state) in enumerate(
            [(0.7, "COMPLETE"), (0.8, "COMPLETE"), (None, "FAIL")]
        )
    ]
    export_automl_search_history(
        SimpleNamespace(trials=trials),
        str(target),
        "model_search",
        "D.csv",
        _runtime=runtime,
    )
    artifact = discover(tmp_path).artifacts[0]
    assert artifact.kind == "csv"
    table = read_table(tmp_path, artifact.path)
    frame = pd.DataFrame(table.rows, columns=table.columns)
    assert analysis_providers("stacking", frame)[0] is automl_analyses
    views = automl_analyses(frame)
    assert views[1].frame.best_recorded_objective.tolist() == [0.7, 0.8]
    assert views[0].frame.trials.sum() == 3


def test_matched_parameter_contrasts_and_parallel():
    import json
    import pandas as pd
    from Dashboards.research.hpo_interactions import interaction_analyses
    from Dashboards.research.parallel import parallel_dimensions

    records = []
    for background, baseline in [(2, 0.4), (3, 0.5)]:
        for level, gain in [("a", 0), ("b", 0.2)]:
            records.append(
                {
                    "params": json.dumps({"model": level, "depth": background}),
                    "f1_score": baseline + gain,
                }
            )
    result = interaction_analyses(pd.DataFrame(records), "test")
    row = result[0].frame.query("parameter == 'model'").iloc[0]
    assert row.matched_backgrounds == 2
    import pytest

    assert row.mean_delta_f1 == pytest.approx(0.2)
    assert result[1].chart == "parallel"
    dimensions = parallel_dimensions(result[1].frame)
    assert len(dimensions) == 3
    model = next(dimension for dimension in dimensions if dimension["label"] == "model")
    assert model["ticktext"] == ['"a"', '"b"']
    assert model["values"] == [0, 1, 0, 1]
    assert dimensions[-1]["values"] == pytest.approx([0.4, 0.6, 0.5, 0.7])
    assert dimensions[-1]["range"] == [0, 1]


def test_parallel_coordinates_reject_excessive_cardinality():
    import pandas as pd
    import pytest

    from Dashboards.research.parallel import parallel_dimensions

    frame = pd.DataFrame(
        {"param: depth": [str(i) for i in range(51)], "f1_score": [0.5] * 51}
    )
    with pytest.raises(ValueError, match="Too many parameter levels"):
        parallel_dimensions(frame)


def test_explicit_ranking_variability_and_size():
    import pandas as pd
    import pytest
    from Dashboards.research.rank_comparisons import (
        importance_stability,
        selection_size_analyses,
    )

    a = pd.DataFrame(
        {
            "feature_name": ["a", "b"],
            "importance_rank": [1, 2],
            "extra_trees_importance": [0.8, 0.2],
            "selected": [True, False],
        }
    )
    b = a.assign(extra_trees_importance=[0.6, 0.4])
    result = importance_stability({"a": a, "b": b})
    assert result[0].frame.set_index("feature_name").loc["a", "mean"] == pytest.approx(
        0.7
    )
    assert result[2].frame.spearman.iloc[0] == pytest.approx(1)
    with pytest.raises(ValueError, match="universes"):
        importance_stability({"a": a, "b": b.assign(feature_name=["a", "c"])})
    subset = pd.DataFrame([{"top_features": '["a", "b"]', "test_f1_score": 0.9}])
    assert selection_size_analyses(subset)[0].frame.selected_count.tolist() == [2]


def test_paired_equivalence_with_predeclared_margin():
    from Dashboards.research.equivalence import tost
    import pytest

    result = tost([-0.001, 0.001, -0.002, 0.002, 0], 0.01)
    assert result["p_tost"] < 0.05
    assert result["ci_lower"] > -0.01 and result["ci_upper"] < 0.01
    assert tost([0.02, 0.03, 0.04, 0.05], 0.01)["p_tost"] > 0.05
    assert tost([0, 0, 0], 0.01) is None
    with pytest.raises(ValueError):
        tost([0, 1, 2], 0)


def test_nemenyi_critical_difference():
    import pandas as pd
    import pytest
    from Dashboards.research.critical_difference import critical_difference_table

    ranks = pd.DataFrame({"classifier": ["A", "B", "C"], "mean_rank": [1.0, 2.0, 3.0]})
    data = critical_difference_table(ranks, 10)
    # Published asymptotic studentized-range quantile for k=3 gives ~1.048.
    assert data.critical_difference.iloc[0] == pytest.approx(1.048, abs=0.002)
    assert data.matched_blocks.tolist() == [10, 10, 10]


def test_coordinator_journal_uses_native_task_and_cache_identity(tmp_path):
    from types import SimpleNamespace
    import json
    from utils.stacking.coordinator_journal import CoordinatorJournal

    cache = (
        tmp_path / "Stacking/Cache_Results" / "D-Stacking_Classifiers_Results_Run_1.csv"
    )
    cache.parent.mkdir(parents=True)
    identity = [
        "combined_files",
        "Original Combined Files",
        "original_only",
        "None",
        "None",
        "default",
        "full",
        "RF",
    ]
    runtime = SimpleNamespace(
        get_cache_file_path=lambda *args, **kwargs: cache,
        build_resume_cache_key=lambda *args: tuple(identity),
    )
    task = {
        "experiment_run": 1,
        "data_source_label": identity[1],
        "experiment_mode": identity[2],
        "augmentation_ratio": None,
        "feature_set": "full",
        "classifier_name": "RF",
        "hyperparameters_enabled": False,
    }
    payload = {
        "config": {},
        "cache_ref_file": "D.csv",
        "execution_mode": "combined_files",
        "attack_types_combined": [],
    }
    journal = CoordinatorJournal(runtime, payload, {1: task}, "execution")
    assert journal.record_status({"status": "running", "global_id": 1, "pid": 123})
    assert journal.record_status(
        {"status": "progress", "global_id": 1, "event": "computed", "pid": 123}
    )
    assert not journal.record_status({"status": "training_eta", "global_id": 1})
    events = sorted(
        (
            json.loads(path.read_text())
            for path in tmp_path.rglob("*.lifecycle_meta.json")
        ),
        key=lambda row: row["sequence"],
    )
    assert [row["state"] for row in events] == ["dequeued", "computed"]
    assert all(row["cache_identity"] == identity for row in events)
    assert events[0]["grid_id"] == events[1]["grid_id"]


def test_coordinator_last_observed_state_is_grid_scoped():
    from Dashboards.research.lifecycle import lifecycle_analyses
    import pandas as pd

    identity = [
        "combined_files",
        "Original",
        "original_only",
        "None",
        "None",
        "default",
        "full",
        "RF",
    ]
    rows = [
        {
            "schema_version": 1,
            "event_kind": "stacking_coordinator_transition",
            "event_id": str(i),
            "grid_id": grid,
            "execution_id": "x",
            "sequence": seq,
            "cache_identity": identity,
            "cache_family": "D",
            "experiment_run": 1,
            "global_id": 1,
            "state": state,
            "recorded_utc": "2026-12-03T00:00:00Z",
        }
        for i, (grid, seq, state) in enumerate(
            [
                ("g1", 1, "dequeued"),
                ("g1", 2, "computed"),
                ("g2", 1, "training_started"),
            ]
        )
    ]
    views = lifecycle_analyses(pd.DataFrame(rows))
    assert set(views[1].frame.state) == {"computed", "training_started"}
    assert "not current liveness" in views[1].note


def test_conversion_source_and_tabular_integrity(tmp_path):
    import hashlib
    import json
    import pandas as pd
    from utils.conversion_integrity import inspect_source, inspect_output
    from utils.conversion_metadata import observed_conversion

    source = tmp_path / "input.csv"
    source.write_bytes(b"a,b\n1,2\n")
    target = tmp_path / "output.txt"
    metadata = inspect_source(source)
    assert metadata["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    observed_conversion(
        lambda frame, path: frame.to_csv(path, sep="\t", index=False),
        pd.DataFrame({"a": [1], "b": [2]}),
        target,
        source_metadata=metadata,
    )
    event = json.loads((tmp_path / "output.txt.conversion_meta.json").read_text())[
        "conversion_events"
    ][0]
    assert event["output_verification"] == "txt_verified"
    assert event["source_size_bytes"] == source.stat().st_size
    assert event["rows_preserved_after_cleaning"]
    link = tmp_path / "link.csv"
    link.symlink_to(source)
    assert inspect_output(link)["output_verification"] == "not_regular"


def test_conversion_source_ratio():
    import pandas as pd
    from Dashboards.research.converter import conversion_analyses

    frame = pd.DataFrame(
        [
            {
                "format": "txt",
                "status": "success",
                "elapsed_time_s": 1,
                "source_size_bytes": 10,
                "output_size_bytes": 8,
                "source_fingerprint_state": "snapshot",
            }
        ]
    )
    views = conversion_analyses(frame)
    ratio = next(view for view in views if view.title.startswith("Output to"))
    assert ratio.frame.output_to_source_byte_ratio.tolist() == [0.8]


def test_wgan_quantile_and_generation_evidence():
    import pandas as pd
    from Dashboards.research.wgan_distribution import distribution_analyses

    report = {
        "classes": [
            {
                "class": "A",
                "feature_quantiles": [
                    {
                        "feature": "x",
                        "levels": [0.1, 0.5, 0.9],
                        "reference": [0, 1, 2],
                        "generated": [1, 2, 3],
                    }
                ],
            }
        ],
        "generation_uniqueness": {
            "verified": True,
            "requested_rows": 5,
            "accepted_unique_rows": 5,
        },
    }
    result = distribution_analyses(pd.DataFrame(), report)
    assert result[0].frame.observed_quantile_gap.tolist() == [1.0]
    assert result[1].frame.fulfillment_fraction.tolist() == [1.0]
    report["classes"][0]["feature_quantiles"][0]["generated"] = [2, 1, 3]
    assert len(distribution_analyses(pd.DataFrame(), report)) == 1


def test_native_pairwise_feature_universe_and_class_drift():
    import pandas as pd
    import pytest
    from Dashboards.research.descriptor_sets import (
        FIELDS,
        feature_universe_analyses,
        class_drift_analyses,
    )

    values = [
        {
            "Dataset A": "A",
            "Dataset B": "B",
            FIELDS[0][0]: 1,
            FIELDS[0][1]: "x",
            FIELDS[1][0]: 1,
            FIELDS[1][1]: "y",
            FIELDS[2][0]: 1,
            FIELDS[2][1]: "z",
        },
        {
            "Dataset A": "A",
            "Dataset B": "C",
            FIELDS[0][0]: 1,
            FIELDS[0][1]: "x",
            FIELDS[1][0]: 1,
            FIELDS[1][1]: "y",
            FIELDS[2][0]: 0,
            FIELDS[2][1]: "None",
        },
    ]
    views = feature_universe_analyses(pd.DataFrame(values))
    assert views[0].frame.feature.tolist() == ["x"]
    assert views[1].frame.set_index("feature").loc["x", "datasets_present"] == 3
    values[1][FIELDS[1][1]] = "w"
    with pytest.raises(ValueError, match="Conflicting"):
        feature_universe_analyses(pd.DataFrame(values))
    drift = class_drift_analyses(
        pd.DataFrame(
            [
                {
                    "Dataset Name": "A",
                    "Class Distribution": "X: 10 (100.0%)",
                    "Number of Samples": "10",
                },
                {
                    "Dataset Name": "B",
                    "Class Distribution": "Y: 10 (100.0%)",
                    "Number of Samples": "10",
                },
            ]
        )
    )
    assert drift[0].frame.class_js_divergence_bits.tolist() == pytest.approx([1.0])


def test_projected_page_validates_tail_and_selects_beyond_preview():
    import pytest
    from Dashboards.research.projected_page import projected_page
    from Dashboards.readers import ArtifactError

    content = b"a,b\n" + b"".join(f"{i},x\n".encode() for i in range(50002))
    total, rows = projected_page(content, "x.csv", ["a"], page=51)
    assert total == 50002 and rows == [("50000",), ("50001",)]
    with pytest.raises(ArtifactError, match="width"):
        projected_page(content + b"bad\n", "x.csv", ["a"])


def test_publication_bundle_hashes_exact_analytical_rows():
    import hashlib
    import io
    import json
    import zipfile
    import pandas as pd
    from Dashboards.research.exports import publication_bundle
    from Dashboards.research.contracts import Analysis

    payload = publication_bundle(
        Analysis("Test", pd.DataFrame({"x": [1, 2]})), "source.csv"
    )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["analytical_rows"] == 2
        assert manifest["source_context"] == "source.csv"
        assert all(
            hashlib.sha256(archive.read(name)).hexdigest() == digest
            for name, digest in manifest["files"].items()
        )


def test_bounded_synthetic_output_and_fresh_evaluation_observations(tmp_path):
    import json
    from types import SimpleNamespace
    from utils.synthetic_dashboard import (
        publish_quality,
        single_source_snapshot,
        stable_source_observation,
        publish_utility,
    )

    source = tmp_path / "D/Data_Augmentation/generated.csv"
    source.parent.mkdir(parents=True)
    source.write_text("a,label\n1,A\n")
    quality = {
        "accepted": True,
        "classes": [{"class": "A", "mean_shift_standardized": 0.2}],
    }
    assert publish_quality(source, quality)
    snapshot = single_source_snapshot([source])
    assert stable_source_observation(snapshot, [source]) == snapshot
    assert single_source_snapshot([source, source]) is None
    cache = tmp_path / "D/Stacking/Cache_Results/D_Run_1.csv"
    cache.parent.mkdir(parents=True)
    identity = [
        "separate_files",
        "TrainingAugmented@25%",
        "original_training_augmented_training",
        "0.25",
        "None",
        "default",
        "full",
        "RF",
    ]
    runtime = SimpleNamespace(
        get_cache_file_path=lambda *args, **kwargs: cache,
        build_resume_cache_key=lambda *args: tuple(identity),
    )
    task = {
        "experiment_run": 1,
        "data_source_label": identity[1],
        "experiment_mode": identity[2],
        "augmentation_ratio": 0.25,
        "feature_set": "full",
        "classifier_name": "RF",
        "hyperparameters_enabled": False,
    }
    payload = {
        "cache_ref_file": "D.csv",
        "config": {},
        "execution_mode": "separate_files",
        "attack_types_combined": None,
    }
    assert publish_utility(
        runtime,
        payload,
        task,
        {"dashboard_source_observation": snapshot},
        {"synthetic_rows": 5},
        {
            "weighted_f1_score": 0.9,
            "dataset": "D",
            "n_samples_train": 25,
            "n_samples_test": 10,
        },
    )
    records = [
        json.loads(path.read_text())
        for path in tmp_path.rglob("*.synthetic_*_meta.json")
    ]
    assert len(records) == 2 and records[0]["source"] == records[1]["source"]
    source.write_text("changed")
    assert stable_source_observation(snapshot, [source]) is None


def test_synthetic_utility_joins_digest_not_filename():
    import pytest
    from Dashboards.research.synthetic_utility import utility_analyses

    key = {"sha256": "a" * 64, "size_bytes": 12}
    quality = {
        "schema_version": 1,
        "event_kind": "synthetic_quality_output_snapshot",
        "event_id": "q",
        "source": key,
        "classes": [{"class": "A", "mean_shift_standardized": 0.2}],
    }
    result = {
        "schema_version": 1,
        "event_kind": "synthetic_utility_source_observation",
        "event_id": "e",
        "source": key,
        "weighted_f1_score": 0.9,
        "synthetic_rows": 5,
        "n_samples_train": 25,
        "augmentation_ratio": 0.25,
        "model_name": "RF",
    }
    views = utility_analyses({"quality.json": quality}, {"different.json": result})
    assert views[0].frame.weighted_f1_score.tolist() == [0.9]
    assert views[1].frame.actual_synthetic_to_original_train_ratio.tolist() == [0.25]
    assert (
        utility_analyses(
            {"quality.json": quality},
            {"same-name.json": {**result, "source": {**key, "sha256": "b" * 64}}},
        )
        == []
    )
    with pytest.raises(ValueError, match="ambiguous"):
        utility_analyses(
            {"a": quality, "b": {**quality, "event_id": "q2"}}, {"e": result}
        )


def test_ga_evolution_preserves_generation_events():
    from Dashboards.research.ga_evolution import generation_evolution

    raw = {
        "state_id": "s",
        "event_id": "e",
        "generation": 1,
        "population_count": 2,
        "members": [
            {
                "mask": "10",
                "selected_count": 1,
                "f1_score": 0.7,
                "pareto_optimal": True,
            },
            {
                "mask": "11",
                "selected_count": 2,
                "f1_score": 0.6,
                "pareto_optimal": False,
            },
        ],
    }
    result = generation_evolution(
        {"one": raw, "two": {**raw, "generation": 2, "event_id": "e2"}}
    )
    assert result[0].frame.generation.tolist() == [1, 2]
    assert result[1].frame.selected_fraction.tolist() == [1.0, 0.5, 1.0, 0.5]


def test_rfe_native_fold_export(tmp_path):
    import json
    from utils.rfe_dashboard import publish_fold_observations

    metrics = [
        [0.8, 0.8, 0.8, 0.8, 0.2, 0.2, 5, 1],
        [0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 4, 1],
    ]
    assert publish_fold_observations(
        tmp_path / "results.csv",
        ["a", "b"],
        metrics,
        [[1, 2], [2, 1]],
        [[1, 0], [0, 1]],
        42,
        1,
        5,
    )
    raw = json.loads(next(tmp_path.glob("*.rfe_folds_meta.json")).read_text())
    assert raw["folds"][1]["weighted_f1_score"] == 0.9
    assert raw["random_state"] == 42


def test_rfe_fold_analytics_preserve_support(tmp_path):
    import json
    import pandas as pd
    from utils.rfe_dashboard import publish_fold_observations
    from Dashboards.research.rfe_folds import fold_analyses

    metrics = [
        [0.8, 0.8, 0.8, 0.8, 0.2, 0.2, 5, 1],
        [0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 4, 1],
    ]
    assert publish_fold_observations(
        tmp_path / "rfe.csv",
        ["a", "b"],
        metrics,
        [[1, 2], [2, 1]],
        [[1, 0], [0, 1]],
        42,
        1,
        5,
    )
    raw = json.loads(next(tmp_path.glob("*.rfe_folds_meta.json")).read_text())
    result = fold_analyses(pd.DataFrame(), raw)
    assert result[-1].frame.selected_fraction.tolist() == [0.5, 0.5]
    assert result[1].frame.weighted_f1_score.tolist() == [0.8, 0.9]


def test_native_optuna_distribution_export_and_fanova(tmp_path):
    import json
    import optuna
    import pandas as pd
    from utils.stacking.automl_study_metadata import publish_study_trials
    from Dashboards.research.fanova import fanova_analyses

    study = optuna.create_study(direction="maximize")
    distributions = {
        "x": optuna.distributions.IntDistribution(0, 4),
        "y": optuna.distributions.IntDistribution(0, 4),
    }
    for x in range(5):
        for y in range(5):
            study.add_trial(
                optuna.trial.create_trial(
                    params={"x": x, "y": y},
                    distributions=distributions,
                    value=(x + 0.01 * y) / 5,
                )
            )
    assert publish_study_trials(study, tmp_path / "history.csv")
    raw = json.loads(next(tmp_path.glob("*.optuna_study_meta.json")).read_text())
    results = fanova_analyses(pd.DataFrame(), raw)
    assert len(results) == 1
    importance = results[0].frame.set_index("parameter").importance
    assert importance["x"] > importance["y"]
    assert abs(importance.sum() - 1) < 1e-8


def test_gpu_sampler_optional_and_throttled(monkeypatch):
    from types import SimpleNamespace
    from utils import gpu_telemetry as gpu

    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/mock/nvidia-smi")
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] == 2
        return SimpleNamespace(stdout="0, GPU-a, 50, 100, 200, N/A\n")

    clock = [0]
    sampler = gpu.GpuSampler(True, clock=lambda: clock[0], runner=runner)
    assert sampler.sample()[0]["gpu_utilization_percent"] == 50
    assert sampler.sample() == []
    clock[0] = 30
    assert "power_w" not in sampler.sample()[0]
    assert len(calls) == 2
    assert gpu.GpuSampler(False, runner=runner).sample() == []


def test_gpu_native_sample_discovery_and_analysis(tmp_path):
    import json
    from Dashboards.catalog import discover
    from Dashboards.research.watcher import watcher_analyses

    path = tmp_path / "Memory_Watch/run/gpu_samples.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "scope": "device_wide",
                "timestamp": "2026-12-03T00:00:00Z",
                "device_uuid": "GPU-a",
                "gpu_utilization_percent": 50,
                "memory_used_mib": 100,
                "memory_total_mib": 200,
            }
        )
        + "\n"
    )
    assert discover(tmp_path).artifacts[0].kind == "jsonl"
    views = watcher_analyses(path.read_bytes(), path.name)
    assert views[0].frame.device_memory_fraction.tolist() == [0.5]
    assert "not target-process" in views[0].note


def test_publication_bundle_neutralizes_spreadsheet_formulas():
    import csv
    import io
    import zipfile
    import pandas as pd
    from Dashboards.research.contracts import Analysis
    from Dashboards.research.exports import publication_bundle

    payload = publication_bundle(
        Analysis("T", pd.DataFrame({"text": ["=2+2", "normal"]})), "test"
    )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        rows = list(
            csv.reader(io.StringIO(archive.read("analysis.csv").decode("utf-8-sig")))
        )
        assert rows == [["text"], ["'=2+2"], ["normal"]]


def test_browser_workspace_choices_are_scoped_to_available_options():
    from Dashboards.preferences import valid_preferences

    assert valid_preferences(
        {"workspace_page": "Data Sources", "workspace_dataset": "D", "path": "/secret"},
        ["Overview", "Data Sources"],
        ["All datasets", "D"],
    ) == {"workspace_page": "Data Sources", "workspace_dataset": "D"}
    assert (
        valid_preferences(
            {"workspace_page": "Hidden", "workspace_dataset": ["D"]},
            ["Overview"],
            ["All datasets"],
        )
        == {}
    )


def test_workspace_restore_survives_widget_cleanup_and_revalidates():
    from Dashboards.preferences import prepare_workspace_state, stage_workspace_restore

    pages = ["Overview", "Data Sources"]
    datasets = ["All datasets", "Example"]
    state = {}
    prepare_workspace_state(state, pages, datasets)
    payload = {
        "kind": "restore",
        "preferences": {
            "workspace_page": "Data Sources",
            "workspace_dataset": "Example",
        },
    }
    assert stage_workspace_restore(state, payload, pages, datasets)
    # An interrupted run may drop widget-associated keys before the next run.
    del state["workspace_page"]
    del state["workspace_dataset"]
    prepare_workspace_state(state, pages, datasets)
    assert state["workspace_page"] == "Data Sources"
    assert state["workspace_dataset"] == "Example"
    assert not stage_workspace_restore(state, payload, pages, datasets)
    prepare_workspace_state(state, pages, ["All datasets"])
    assert state["workspace_dataset"] == "All datasets"


def test_workspace_pending_restore_does_not_overwrite_user_action():
    from Dashboards.preferences import prepare_workspace_state, stage_workspace_restore

    pages = ["Overview", "Data Sources"]
    datasets = ["All datasets", "Example"]
    state = {"workspace_page": "Overview", "workspace_dataset": "All datasets"}
    assert stage_workspace_restore(
        state,
        {"kind": "restore", "preferences": {"workspace_dataset": "Example"}},
        pages,
        datasets,
    )
    state["_workspace_preferences_changed"] = True
    prepare_workspace_state(state, pages, datasets)
    assert state["workspace_dataset"] == "All datasets"
