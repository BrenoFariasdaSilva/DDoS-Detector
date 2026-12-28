"""Validate declared and unknown experiment coverage separately."""

from utils.ablation.coverage import inventory
from utils.ablation.readers import Artifact
from utils.ablation.studies import Analysis


def plan() -> Artifact:
    """Declare three distinct tasks without assuming a Cartesian grid."""
    tasks = []
    for model in ("skipped", "pending", "absent"):
        tasks.append(
            dict(
                cache_family="example",
                experiment_run=17,
                skip=model == "skipped",
                resource_pending=model == "pending",
                cache_identity=["separate_files", "Original", "original_only", "0.0", "[]", "default", "new", model],
            )
        )
    payload = dict(
        schema_version=1,
        plan_kind="runtime_stacking_plan",
        cache_family="example",
        experiment_run=17,
        execution_mode="separate_files",
        records=tasks,
    )
    return Artifact("site", "plan.json", "plan", "digest", ((1, payload),))


def test_coverage_with_no_results() -> None:
    """Keep scheduled gaps, resource delays and intentional skips distinct."""
    tables = inventory("site", [], [plan()], [], Analysis({"augmentation": []}, []))
    assert {row["status"] for row in tables["Experiment_Coverage"]} == {
        "planner_skipped",
        "resource_pending",
        "planned_not_observed",
    }
    assert len(tables["Missing_Experiments"]) == 2
    assert not tables["Experimental_Dimensions"]
    assert tables["Study_Availability"][0]["status"] == "insufficient evidence"
    assert not inventory("site", [], [], [], Analysis({}, []))["Missing_Experiments"]


def test_invalid_and_duplicate_plan_scope() -> None:
    """Quarantine inconsistent plans without assigning failures to their tasks."""
    wrong = plan()
    wrong.records[0][1]["dataset_reference"] = "elsewhere"
    tables = inventory("site", [], [wrong], [], Analysis({}, []))
    assert tables["Plan_Errors"] and not tables["Missing_Experiments"]
    tables = inventory("site", [], [plan(), plan()], [], Analysis({}, []))
    assert {row["status"] for row in tables["Experiment_Coverage"]} == {"ambiguous_plan"}


def test_plan_counts_only_eligible_scoped_measurements() -> None:
    """An observed task must match family, run and canonical identity exactly."""
    from utils.ablation.observations import reconcile

    task = plan()
    payload = task.records[0][1]
    payload["cache_family"] = "Cache-example.csv"
    for entry in payload["records"]:
        entry["cache_family"] = "Cache-example.csv"
    row = dict(
        experiment_run=17,
        model_name="absent",
        data_source="Original",
        experiment_mode="original_only",
        execution_mode="separate_files",
        augmentation_ratio=0,
        attack_types_combined="[]",
        feature_set="new",
        hyperparameter_mode="default",
        weighted_f1_score=0.75,
    )
    results, audit = reconcile([Artifact("site", "Cache-example_Run_17.csv", "cache", "d", ((2, row),))])
    tables = inventory("site", results, [task], audit, Analysis({}, []))
    (summary,) = tables["Run_Coverage"]
    assert summary["eligible"] == 2 and summary["coverage"] == 0.5
    assert len(tables["Missing_Experiments"]) == 1


def test_separate_file_scope_and_local_availability() -> None:
    """Accept an input filename only in its declared parent and isolate study availability."""
    task = plan()
    task.records[0][1]["dataset_reference"] = "Datasets/site/input.csv"
    analysis = Analysis(
        {"augmentation": [{"dataset": "other"}], "cross_dataset": [{"means": {"site": 1, "other": 2}}]}, []
    )
    tables = inventory("site", [], [task], [], analysis)
    assert not tables["Plan_Errors"]
    assert [entry["status"] for entry in tables["Study_Availability"]] == ["insufficient evidence", "available"]
    task.records[0][1]["dataset_reference"] = "Datasets/other/input.csv"
    assert inventory("site", [], [task], [], analysis)["Plan_Errors"]
