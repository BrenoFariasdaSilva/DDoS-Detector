"""Producer-plan reconciliation preserves eligibility and unknown scope."""

import json
from types import SimpleNamespace

import pytest

from Dashboards.readers import ArtifactError
from Dashboards.research.methodology_coverage import (
    compatible_plan_paths,
    load_plan_reconciliation,
    reconcile_plan,
)

SOURCE = "D/Stacking/Cache_Results/F-Stacking_Classifiers_Results_Run_1.csv"
PLAN = "D/Stacking/Dashboard_Plans/F-Stacking_Classifiers_Results_Run_1.plan_meta.json"
FAMILY = "F-Stacking_Classifiers_Results.csv"


def identity(model):
    return ["separate_files", "Original", "original_only", "0.0", "None", "default", "Full Features", model]


def observation(model, run=1, score="0.8"):
    return dict(
        cache_family=FAMILY,
        cache_identity=json.dumps(identity(model)),
        experiment_run=run,
        dataset="D",
        execution_mode="separate_files",
        data_source="Original",
        experiment_mode="original_only",
        augmentation_ratio="0.0",
        feature_set="Full Features",
        hyperparameter_mode="default",
        model_name=model,
        cv_method="split",
        n_samples_test="100",
        weighted_f1_score=score,
        accuracy="0.9",
        source_artifact=SOURCE,
        source_row=2,
    )


def plan(records):
    return dict(
        schema_version=1,
        plan_kind="runtime_stacking_plan",
        cache_family=FAMILY,
        experiment_run=1,
        execution_mode="separate_files",
        published_utc="2026-12-10T00:00:00Z",
        records=[
            dict(cache_family=FAMILY, cache_identity=identity(model), experiment_run=1, skip=skip)
            for model, skip in records
        ],
    )


def test_exact_eligible_denominator_and_out_of_plan():
    result = reconcile_plan(
        plan([("A", False), ("B", False), ("C", True), ("D", True)]),
        [observation("A"), observation("D"), observation("X"), observation("A", run=2)],
        source_path=SOURCE,
    )
    assert result["eligible"] == 2
    assert result["completed_eligible"] == 1
    assert result["coverage"] == 0.5
    assert [(row["status"], row["plan_eligible"]) for row in result["rows"]] == [
        ("completed", True),
        ("planned_not_observed", True),
        ("planner_skipped", False),
        ("completed", False),
        ("out_of_plan", None),
    ]
    assert result["outside_plan_runs"] == [2]


def test_unresolved_identity_stays_pending_without_affecting_other_evidence():
    item = plan([("A", False), ("B", False), ("C", True)])
    item["records"][0]["resource_pending"] = True
    rows = [observation(model) for model in ("A", "B", "C")]
    before = json.dumps([item, rows])
    result = reconcile_plan(item, rows, source_path=SOURCE)
    assert result["eligible"] == 2 and result["completed_eligible"] == 1
    assert [row["status"] for row in result["rows"]] == ["planned_not_observed", "completed", "completed"]
    assert result["rows"][0]["source_artifact"] is None
    assert json.dumps([item, rows]) == before


@pytest.mark.parametrize("pending,skip", [("true", False), (True, True)])
def test_invalid_resource_pending_marker_is_rejected(pending, skip):
    item = plan([("A", skip)])
    item["records"][0]["resource_pending"] = pending
    with pytest.raises(ValueError, match="resource status"):
        reconcile_plan(item, [observation("A")], source_path=SOURCE)


def test_missing_metric_is_not_completed():
    result = reconcile_plan(plan([("A", False)]), [observation("A", score="")], source_path=SOURCE)
    assert result["rows"][0]["status"] == "missing_metric"
    assert result["completed_eligible"] == 0


def test_all_planned_tasks_missing_without_observations():
    result = reconcile_plan(plan([("A", False), ("B", True)]), [], source_path=SOURCE)
    assert result["eligible"] == 1
    assert result["completed_eligible"] == 0
    assert [row["status"] for row in result["rows"]] == ["planned_not_observed", "planner_skipped"]


def test_different_cache_family_is_rejected():
    with pytest.raises(ArtifactError, match="family"):
        reconcile_plan(
            plan([("A", False)]),
            [observation("A")],
            source_path="D/Stacking/Cache_Results/F-Stacking_Classifiers_Results_EXTRA_Run_1.csv",
        )


def test_dataset_reference_must_match_selected_result_root():
    item = plan([("A", False)])
    item["dataset_reference"] = "Other/Dataset"
    with pytest.raises(ArtifactError, match="dataset reference differs"):
        reconcile_plan(item, [observation("A")], source_path=SOURCE)
    item["dataset_reference"] = "Datasets/D"
    assert reconcile_plan(item, [observation("A")], source_path=SOURCE)["completed_eligible"] == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(schema_version=2),
        lambda p: p["records"].append(dict(p["records"][0])),
        lambda p: p["records"][0].update(experiment_run=2),
        lambda p: p["records"][0].update(skip="false"),
    ],
)
def test_corrupt_or_unsupported_plan_is_rejected(change):
    item = plan([("A", False)])
    change(item)
    with pytest.raises(ValueError):
        reconcile_plan(item, [observation("A")], source_path=SOURCE)


def test_plan_discovery_is_bound_to_selected_root():
    artifacts = [
        SimpleNamespace(kind="json", path=PLAN),
        SimpleNamespace(kind="json", path="Other/Stacking/Dashboard_Plans/a.plan_meta.json"),
    ]
    assert compatible_plan_paths(artifacts, SOURCE) == [PLAN]
    assert compatible_plan_paths(artifacts, "D/Stacking/Statistics/Within_Runs/Observations.csv") == [PLAN]
    assert compatible_plan_paths([], SOURCE) == []


def test_changed_plan_is_rejected(tmp_path, monkeypatch):
    import Dashboards.research.methodology_coverage as module

    file = tmp_path / PLAN
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(plan([("A", False)])))
    original = module.read_bytes
    calls = 0

    def changed(root, relative, budget):
        nonlocal calls
        calls += 1
        return original(root, relative, budget) if calls == 1 else b"{}"

    monkeypatch.setattr(module, "read_bytes", changed)
    with pytest.raises(ArtifactError, match="changed"):
        load_plan_reconciliation(tmp_path, PLAN, SOURCE, [observation("A")])
