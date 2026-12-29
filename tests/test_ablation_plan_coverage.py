"""Generated producer snapshots with stable identities, explicit failures and partial evidence."""

import copy
from dataclasses import replace
import json
from zipfile import ZipFile

import pytest

from utils.ablation.archives import read_archive
from utils.ablation.coverage import inventory
from utils.ablation.observations import reconcile
from utils.ablation.readers import Artifact
from utils.ablation.studies import Analysis

FAMILY = "Cache-sample_Results.csv"
PLAN = "Stacking/Dashboard_Plans/Cache-sample_Results_Run_17.plan_meta.json"
CACHE = "Stacking/Cache_Results/Cache-sample_Results_Run_17.csv"


def task(name="A", **changes):
    return (
        dict(
            cache_family=FAMILY,
            experiment_run=17,
            skip=False,
            cache_identity=[
                "separate_files",
                "Original",
                "original_only",
                "0.0",
                "None",
                "default",
                "Full Features",
                name,
            ],
        )
        | changes
    )


def plan(*tasks, **changes):
    payload = (
        dict(
            schema_version=1,
            plan_kind="runtime_stacking_plan",
            execution_mode="separate_files",
            dataset_reference="Datasets/site/sample.csv",
            cache_family=FAMILY,
            experiment_run=17,
            records=list(tasks),
        )
        | changes
    )
    return Artifact("site", PLAN, "plan", "plan", ((1, payload),))


def result(model="A", **changes):
    return (
        dict(
            dataset="Datasets/site/sample.csv",
            model_name=model,
            execution_mode="separate_files",
            data_source="Original",
            experiment_mode="original_only",
            augmentation_ratio=0,
            feature_set="Full Features",
            hyperparameter_mode="default",
            attack_types_combined="[]",
            weighted_f1_score=0.75,
        )
        | changes
    )


def cache(*rows):
    return Artifact("site", CACHE, "cache", "cache", tuple(enumerate(rows, 2)))


def event(model="A", **changes):
    payload = (
        dict(
            schema_version=1,
            event_kind="stacking_cache_persistence",
            state="persistence_failed",
            recorded_utc="2026-12-29T14:00:00+00:00",
            event_id="1" * 32,
            cache_family=FAMILY,
            experiment_run=17,
            cache_identity=task(model)["cache_identity"],
        )
        | changes
    )
    return Artifact("site", "event.json", "event", "event", ((1, payload),))


def tables(*artifacts):
    results, audit = reconcile(artifacts)
    return inventory(artifacts[0].dataset, results, artifacts, audit, Analysis({}, []))


def test_unique_eligible_denominator_with_skip_pending_and_historical_rows():
    p = plan(task(), task("B", skip=True), task("C", resource_pending=True), task("D"), task("E"))
    evidence = [
        p,
        cache(result(), result("B"), result("C"), result("other"), result("D", weighted_f1_score=None)),
        event("E"),
    ]
    before = copy.deepcopy(evidence)
    output = tables(*evidence)
    assert evidence == before
    (run,) = output["Run_Coverage"]
    assert (run["run"], run["eligible"], run["completed"], run["coverage"]) == (17, 4, 1, 0.25)
    assert (run["pending"], run["failed"], run["skipped"], run["excluded"]) == (2, 1, 1, 2)
    rows = {r["classifier"]: r for r in output["Experiment_Coverage"]}
    assert rows["B"]["status"] == "planner_skipped" and rows["B"]["plan_eligible"] is False
    assert rows["C"]["status"] == "resource_pending" and rows["C"]["observations"]
    assert rows["D"]["status"] == "missing_metric"
    assert rows["E"]["status"] == "persistence_failed" and "Model execution outcome is unknown" in rows["E"]["reason"]
    assert rows["other"]["status"] == "out_of_plan"
    assert {r["classifier"] for r in output["Missing_Experiments"]} == {"C", "D", "E"}


def test_duplicate_scopes_tasks_and_results_are_counted_once():
    scope = plan(task(), task(), task("X", skip=True))
    duplicate = plan(task("X", skip=True), task())
    output = tables(scope, duplicate, cache(result(), result()))
    (run,) = output["Run_Coverage"]
    assert (run["eligible"], run["completed"], run["skipped"], run["duplicates"]) == (1, 1, 1, 4)
    assert run["coverage"] == 1 and run["status"] == "complete"
    assert {r["resolved_status"] for r in output["Experiment_Coverage"]} == {"completed", "planner_skipped"}
    assert not output["Missing_Experiments"]


@pytest.mark.parametrize(
    "rival",
    [
        plan(task("B")),
        plan(task(skip=True)),
        plan(task(resource_pending=True)),
        plan(task(), task(skip=True)),
        plan(task(), dataset_reference="Datasets/site/else.csv"),
    ],
)
def test_competing_plans_are_not_unioned_or_silently_selected(rival):
    for proposals in ((plan(task()), rival), (rival, plan(task()))):
        output = tables(*proposals, cache(result()))
        (run,) = output["Run_Coverage"]
        assert run["status"] == "unknown" and run["eligible"] is None and run["coverage"] is None
        assert output["Plan_Errors"] and not output["Missing_Experiments"]
        assert all(r["category"] == "inconsistent" for r in output["Experiment_Coverage"])


@pytest.mark.parametrize(
    "bad",
    [
        plan(task(), schema_version=True),
        plan(task(), experiment_run=True),
        plan(task(skip="false")),
        plan(task(cache_identity=["a"] * 8)),
        plan(task(), execution_mode="combined_files"),
        plan(task(), dataset_reference="Datasets/other/sample.csv"),
        plan(task(), task(resource_pending=1)),
        plan(task(experiment_run=9), experiment_run=9),
        replace(plan(task()), errors=("incomplete",)),
    ],
)
def test_bad_scope_or_partial_plan_does_not_publish_a_denominator(bad):
    output = tables(bad, cache(result()))
    assert output["Plan_Errors"] and not output["Missing_Experiments"]
    assert all(r["eligible"] is None and r["coverage"] is None for r in output["Run_Coverage"])


def test_projection_or_unplanned_event_is_not_a_runtime_plan():
    output = tables(plan(task(), plan_kind="projection"), cache(result()), event())
    assert output["Plan_Errors"] and not output["Run_Coverage"]
    (row,) = output["Experiment_Coverage"]
    assert row["status"] == "unknown_completion" and row["failed_events"] == 1
    assert not output["Missing_Experiments"]


@pytest.mark.parametrize(
    "observations,reason",
    [
        (cache(result(), result(weighted_f1_score=0.5)), "inconsistent"),
        (cache(result(), result(seed=2)), "ambiguous_observation"),
        (cache(result(dataset="Datasets/other/sample.csv")), "source_mismatch"),
        (cache(result(weighted_f1_score=3)), "inconsistent"),
    ],
)
def test_conflicts_and_unequal_populations_do_not_become_missing_jobs(observations, reason):
    output = tables(plan(task()), observations)
    (row,) = output["Experiment_Coverage"]
    assert row["status"] == reason and row["category"] == "inconsistent"
    assert output["Run_Coverage"][0]["coverage"] == 0 and not output["Missing_Experiments"]


def test_lifecycle_evidence_is_not_a_measurement():
    p = plan(task())
    verified = event(state="persistence_verified", event_id="2" * 32)
    output = tables(p, event(), event(), verified)
    (row,) = output["Experiment_Coverage"]
    assert row["category"] == "unknown" and row["failed_events"] == row["verified_events"] == 1
    assert row["duplicate_count"] == 1 and output["Run_Coverage"][0]["completed"] == 0
    valid = tables(p, event(), cache(result()))
    assert valid["Run_Coverage"][0]["completed"] == 1
    reused = tables(p, event(), event(state="persistence_verified"))
    assert reused["Plan_Errors"] and reused["Experiment_Coverage"][0]["category"] == "inconsistent"
    unrelated = tables(p, event(event_kind="stacking_coordinator_transition"), event(recorded_utc="not a date"))
    assert unrelated["Run_Coverage"][0]["pending"] == 1 and unrelated["Plan_Errors"]


@pytest.mark.parametrize("corrupt", [False, True])
def test_partial_archives_do_not_require_other_runs_or_raw_inputs(tmp_path, corrupt):
    source = tmp_path / "portable.zip"
    with ZipFile(source, "w") as output:
        output.writestr("site/" + PLAN, json.dumps(plan(task(), task("B")).records[0][1]))
        if corrupt:
            output.writestr("site/" + CACHE, b"\xff\x00")
        else:
            row = result()
            output.writestr("site/" + CACHE, ",".join(row) + "\n" + ",".join(map(str, row.values())) + "\n")
    report = tables(*read_archive(source))
    (run,) = report["Run_Coverage"]
    assert run["eligible"] == 2 and run["status"] == "partial"
    assert run["coverage"] == (0 if corrupt else 0.5)
    assert (run["unknown"], run["pending"]) == ((2, 0) if corrupt else (0, 1))


def test_sparse_runs_and_combined_attacks_use_only_declared_populations():
    both = task(experiment_run=63)
    both["cache_identity"] = [
        "combined_files",
        "Original Combined Files",
        "original_only",
        "0.0",
        '["a", "z"]',
        "default",
        "Full Features",
        "A",
    ]
    combined = replace(
        plan(both, experiment_run=63, execution_mode="combined_files", dataset_reference="Datasets/site/"),
        source=PLAN.replace("_17.", "_63."),
    )
    data = replace(
        cache(
            result(
                dataset="Datasets/site/",
                execution_mode="combined_files",
                data_source="Original Combined Files",
                attack_types_combined='["z","a"]',
            )
        ),
        source=CACHE.replace("_17.", "_63."),
    )
    output = tables(combined, data, plan(task(), task("B")), cache(result()))
    counts = {row["run"]: (row["eligible"], row["completed"]) for row in output["Run_Coverage"]}
    assert counts == {17: (2, 1), 63: (1, 1)}


def test_colliding_event_ids_never_leave_first_failure_counted():
    first, second = event(), event("B", state="persistence_verified")
    rows = []
    for events in ((first, second), (second, first)):
        report = tables(plan(task(), task("B")), *events)
        rows.append(report["Experiment_Coverage"])
        assert all(not row["failed_events"] and not row["verified_events"] for row in rows[-1])
        assert report["Run_Coverage"][0]["inconsistent"] == 2
    assert rows[0] == rows[1]


def test_exclude_partial_uses_only_completed_identities(tmp_path, monkeypatch):
    from utils.ablation.configuration import resolve
    from utils.ablation.runner import process

    monkeypatch.chdir(tmp_path)
    evidence = [plan(task(), task("skip", skip=True)), cache(result(), result("unknown"), result("skip"))]
    flags = ["--coverage-only", "--exclude-partial-runs"]
    complete = process("site", evidence, resolve(flags))
    assert [r.row["model_name"] for r in complete.results] == ["A"]
    disabled = process("site", evidence, resolve([*flags, "--no-dashboard-events"]))
    assert not disabled.results and not disabled.coverage["Run_Coverage"]
    assert len(disabled.coverage["Source_Files"]) == 2


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("errors", [(), ("truncated",)])
def test_named_unusable_sidecar_disputes_scope(reverse, errors):
    valid = plan(task())
    rival = Artifact("site", "other/" + PLAN, "unknown", "rival", ((1, {}),), errors)
    pair = [valid, rival]
    if reverse:
        pair.reverse()
    output = tables(*pair, cache(result()))
    (run,) = output["Run_Coverage"]
    assert output["Plan_Errors"] and run["eligible"] is None and run["coverage"] is None


def test_target_namespace_separates_plans_and_cache():
    def targeted(item):
        return replace(item, source=item.source.replace("Stacking/", "Stacking/Target-v1-" + "a" * 24 + "/"))

    task_plan = targeted(plan(task()))
    historical = cache(result())
    (run,) = tables(task_plan, historical, event())["Run_Coverage"]
    assert run["pending"] == 1 and run["completed"] == run["failed"] == 0
    current = targeted(historical)
    report = tables(task_plan, current, historical)
    assert len(report["Metric_Audit"]) == 2
    assert report["Run_Coverage"][0]["completed"] == 1
    assert (
        tables(task_plan, historical, targeted(replace(event(), source="Stacking/event.json")))["Run_Coverage"][0][
            "failed"
        ]
        == 1
    )


def test_misspelled_competing_plan():
    rival = replace(plan(task(), plan_kind="runtime_stacking_pla"), source="other/" + PLAN)
    (run,) = tables(plan(task()), rival, cache(result()))["Run_Coverage"]
    assert run["eligible"] is None


@pytest.mark.parametrize("field", ["average", "averaging", "zero_division"])
def test_distinct_metric_contracts_do_not_collapse(field):
    evidence = cache(result(**{field: 0}), result(**{field: 1}))
    report = tables(plan(task()), evidence)
    assert len(report["Metric_Audit"]) == 2
    assert report["Run_Coverage"][0]["inconsistent"] == 1
