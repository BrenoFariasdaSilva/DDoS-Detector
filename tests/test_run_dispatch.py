"""Exercise the real selected-run data, planning, transaction and recovery paths."""

from collections import Counter
import json
import os
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import stacking
from utils.stacking import run_dispatch, run_scheduler
from utils.stacking.run_artifacts import preparing_inputs, read_artifact
from utils.stacking.run_inputs import Population, RunView


@pytest.fixture(autouse=True)
def capture_lifecycle(monkeypatch):
    """Mirror the structured sink into test capture alongside the normal rendered output."""
    render = run_scheduler.write_event

    def capture(event):
        render(event)
        # A worker can write to the same descriptor between print's text and newline.
        sys.stdout.write("TEST_EVENT " + json.dumps(event) + "\n")
        sys.stdout.flush()

    monkeypatch.setattr(run_dispatch, "write_event", capture)
    monkeypatch.setattr(run_scheduler, "write_event", capture)


def _events(output):
    return [json.loads(line.split("TEST_EVENT ", 1)[1]) for line in output.splitlines() if "TEST_EVENT {" in line]


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """Use an isolated two-class dataset and no external notification or rendering services."""
    monkeypatch.chdir(tmp_path)
    root = Path("Datasets/CICDDoS2019/01-12")
    samples = root / "Data_Augmentation/Samples"
    samples.mkdir(parents=True)
    source = root / "flows.csv"
    synthetic = samples / "flows_data_augmented.csv"
    rng = np.random.default_rng(78)
    for path in (source, synthetic):
        frame = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"])
        frame["Label"] = [0, 1] * 60
        frame.to_csv(path, index=False)
    cfg = stacking.get_default_config()
    cfg["evaluation"].update(n_jobs=1, feature_extraction_n_jobs=1, experiment_run_workers={6: 1, 2: 1})
    cfg["execution"].update(dataset_path=str(root) + "/", test_data_augmentation=True)
    cfg["stacking"].update(
        enabled_classifiers=["Decision Tree"],
        model_recovery=False,
        keep_trained_models=False,
        augmentation_ratios=[0.25, 0.5, 0.75, 1.0],
        sort_pending_by_elapsed_time=True,
        cache_statistics={"enabled": False},
    )
    cfg["stacking"]["memory_management"]["spill_min_array_nbytes"] = 0
    cfg["stacking"]["methods"].update(
        automl=False, stacking=False, feature_selection=False, hyperparameter_optimization=False, augmentation=True
    )
    cfg["stacking"]["feature_sets_config"].update(
        use_full=True, use_ga=False, use_pca=False, use_rfe=False, use_extra_trees=False
    )
    for key in ("telegram", "logging", "explainability", "plotting"):
        cfg.setdefault(key, {})["enabled"] = False
    monkeypatch.setattr(stacking, "TELEGRAM_BOT", None)
    monkeypatch.setattr(stacking, "save_combined_files_results_to_csv", lambda *a, **kw: root)
    monkeypatch.setattr(stacking, "save_combined_files_augmentation_comparison", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "save_stacking_results", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "save_augmentation_comparison_results", lambda *a, **kw: None)
    monkeypatch.setattr(run_scheduler, "_budget", lambda *args: run_scheduler.RunBudget(2**31, 2**31, 2))
    monkeypatch.setattr(run_scheduler, "_interpreter_bytes", lambda: 400 * 2**20)
    return cfg, source, synthetic


def _execute(cfg, source, combined):
    cfg["stacking"]["combined_files_evaluation"] = combined
    cfg["execution"]["execution_mode"] = "combined_files" if combined else "separate_files"
    if combined:
        stacking.execute_combined_files_mode_pipeline([str(source)], "fixture", config=cfg)
    else:
        stacking.orchestrate_all_combinations(str(source), config=cfg)


@pytest.mark.parametrize("combined", [True, False])
def test_process_trace_and_durable_resume(inputs, combined, capfd):
    """Both orchestrators must prepare once and reclassify committed rows on restart."""
    cfg, source, synthetic = inputs
    reads: list[tuple] = []
    original = pd.read_csv

    def observe(path, *args, **kw):
        if isinstance(path, (Path, str)) and Path(path).resolve() in {source.resolve(), synthetic.resolve()}:
            reads.append((os.getpid(), Path(path).name))
        return original(path, *args, **kw)

    with patch.object(pd, "read_csv", side_effect=observe):
        _execute(cfg, source, combined)
    assert reads == [(os.getpid(), source.name), (os.getpid(), synthetic.name)]
    events = _events(capfd.readouterr().out)
    states = [event["state"] for event in events]
    assert len({event["execution_id"] for event in events}) == 1
    assert states.index("original_ready") < states.index("synthetic_ready") < states.index("staging_released")
    assert states.index("staging_released") < states.index("classified")
    assert max(i for i, state in enumerate(states) if state == "classified") < states.index("reserved")
    assert states.index("reserved") < states.index("active") < states.index("fit") < states.index("committed")
    assert states[-1] == "cleanup"
    assert [event["run_id"] for event in events if event["state"] == "finalized"] == [2, 6]
    fits = [event for event in events if event["state"] == "fit"]
    assert Counter(event["run_id"] for event in fits) == {2: 5, 6: 5}
    assert len({event["pid"] for event in fits} - {os.getpid()}) == 2
    assert states.count("committed") == 10
    for state in ("evaluating", "fit", "phase_granted"):
        related = [e for e in events if e["state"] == state and (state != "phase_granted" or e["train_rows"])]
        assert Counter((e["run_id"], e.get("identity")) for e in related) == Counter(
            (e["run_id"], e["identity"]) for e in events if e["state"] == "committed"
        )
    assert all(e["scope"] == "experiment" and e["role"] == "Evaluator" for e in fits)
    assert all(e["scope"] == "shared" for e in events if not e["run_id"])
    caches = sorted(source.parent.rglob("Cache*Run_*.csv"))
    assert len(caches) == 2
    for run, cache in zip((2, 6), caches, strict=True):
        assert cache.read_bytes() == Path(str(cache) + ".bak").read_bytes()
        frame = original(cache)
        assert frame.shape == (5, 40)
        assert set(frame.experiment_run) == {run}
        assert set(frame.n_samples_test) == {24}
        assert set(frame.n_samples_train) == {96, 120, 144, 168, 192}
        assert frame.augmentation_ratio.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    first = caches[0].read_bytes()
    for path in (caches[0], Path(str(caches[0]) + ".bak")):
        original(path, dtype=str, keep_default_na=False).iloc[::-1].to_csv(path, index=False)
    caches[1].unlink()  # The backup alone is authoritative.
    with patch.object(run_dispatch, "execute_runs", side_effect=AssertionError("cached run launched")):
        for _ in range(2):
            _execute(cfg, source, combined)
            recovered = _events(capfd.readouterr().out)
            assert [event["recovered"] for event in recovered if event["state"] == "classified"] == [5, 5]
            assert not any(event["state"] == "synthetic_ready" for event in recovered)
            for path in caches:
                assert original(path).augmentation_ratio.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"]["enabled_classifiers"].append("KNN")
    _execute(cfg, source, combined)
    resumed = _events(capfd.readouterr().out)
    assert [(e["run_id"], e["inline"]) for e in resumed if e["state"] == "reserved"] == [(6, True)]
    assert [json.loads(e["identity"])[-1] for e in resumed if e["state"] == "committed"] == ["KNN"] * 5
    assert caches[0].read_bytes() == first


def test_descriptor_lifetime_and_source_change(inputs, tmp_path):
    """Verify immutable mapped arrays, compact IPC and a non-owning close."""
    cfg, source, synthetic = inputs
    directory = tmp_path / "scope"
    directory.mkdir()
    frame = pd.read_csv(source)
    owner = stacking.CombinedDatasetSession(frame, [source], directory)
    try:
        owner.get_synthetic([synthetic], lambda: pd.read_csv(synthetic), ["a", "b", "c"], 0, 32)
        population = Population.publish(owner)
        assert len(pickle.dumps(population)) < 2048
        view = RunView(population, True)
        try:
            assert not view.synthetic.matrix.flags.writeable
            assert not view.load_original()["a"].values.flags.writeable
            np.testing.assert_array_equal(view.synthetic.matrix, pd.read_csv(synthetic).iloc[:, :-1].values)
        finally:
            view.close()
        assert (directory / "synthetic/synthetic.dat").is_file()
        synthetic.write_text("changed")
        with pytest.raises(RuntimeError, match="sources changed"):
            RunView(population, True)
    finally:
        owner.close()


def test_artifact_parses_are_scoped_and_retargeting_is_detected(inputs, tmp_path):
    """A common table may select different rows without sharing mutable data."""
    _, source, synthetic = inputs
    link = tmp_path / "selector.csv"
    link.symlink_to(source.resolve())
    with patch.object(pd, "read_csv", wraps=pd.read_csv) as reader, preparing_inputs() as reads:
        first = read_artifact(reader, link)
        first.columns = ["x", "y", "z", "class"]
        second = read_artifact(reader, link)
        assert reader.call_count == 1 and second.columns[0] == "a"
    assert not reads.frames
    link.unlink()
    link.symlink_to(synthetic.resolve())
    with pytest.raises(RuntimeError, match="sources changed"):
        reads.verify()


def test_separate_publication_retains_sibling_rows(inputs, tmp_path):
    """A late sibling and a repeated export must preserve both datasets in deterministic order."""
    from utils.stacking.reporting_pipeline import _publish_separate

    cfg, _, _ = inputs
    cfg = stacking.build_experiment_run_config(cfg, 2)
    path = tmp_path / "summary.csv"
    with patch.object(stacking, "generate_table_image_from_dataframe"):
        for source, score in [("b", 0.5), ("a", 0.75), ("b", 1.0)]:
            frame = pd.DataFrame([{"dataset": source, "experiment_run": 2, "accuracy": score}])
            _publish_separate(frame, path, cfg, stacking)
    assert pd.read_csv(path).to_dict("list") == {"dataset": ["a", "b"], "experiment_run": [2, 2], "accuracy": [0.75, 1]}


def test_hpo_reuse_and_recovery(inputs, capfd):
    """Select optimized and default variants for the same model with one HPO parse per scope."""
    cfg, source, _ = inputs
    cfg["stacking"]["methods"].update(augmentation=False, hyperparameter_optimization=True, feature_selection=True)
    cfg["stacking"]["feature_sets_config"]["use_ga"] = True
    selector = source.parent / "Feature_Analysis/Genetic_Algorithm/Genetic_Algorithm_Results.csv"
    selector.parent.mkdir(parents=True)
    pd.DataFrame([{"run_index": "best", "best_features": '["a", "c"]'}]).to_csv(selector, index=False)
    table = source.parent / "Classifiers_Hyperparameters/Hyperparameter_Optimization_Results.csv"
    table.parent.mkdir()
    row = {
        "dataset_path": str(source.parent),
        "dataset_name": "CICDDoS2019-Dataset",
        "base_csv": source.name,
        "dataset": source.name,
        "model": "Decision Tree",
        "best_params": '{"max_depth": 3}',
        "feature_selection_method": "Genetic Algorithm",
        "elapsed_time_s": "1.25",
    }
    pd.DataFrame([row]).to_csv(table, index=False)
    with patch.object(pd, "read_csv", wraps=pd.read_csv) as reader:
        _execute(cfg, source, True)
    for artifact in (table, selector):
        assert sum(str(call.args[0]).endswith(artifact.name) for call in reader.call_args_list) == 1
    events = _events(capfd.readouterr().out)
    assert Counter(e["run_id"] for e in events if e["state"] == "fit") == {2: 4, 6: 4}
    for cache in source.parent.rglob("Cache*Run_*.csv"):
        frame = pd.read_csv(cache)
        assert set(frame.n_features) == {2, 3}
        assert set(frame.hyperparameters_enabled) == {False, True}
    with patch.object(run_dispatch, "execute_runs", side_effect=AssertionError("repeat fit")):
        _execute(cfg, source, True)


def test_sparse_inline_and_late_refusal(inputs, monkeypatch, capfd):
    """Preserve only durable work across a rejected fit and retry in numeric sparse order."""
    from dataclasses import replace
    from utils.stacking.run_budget import AdmissionError
    from utils.stacking.run_resources import Reservations

    cfg, source, _ = inputs
    cfg["stacking"]["augmentation_ratios"] = [0.25]
    monkeypatch.setattr(run_scheduler, "_interpreter_bytes", lambda: 3 * 2**30)
    estimate = Reservations.estimate

    def refuse_second(self, key, *measurements):
        demand = estimate(self, key, *measurements)
        if measurements and key[2] == 0.25:
            return replace(demand, fit_bytes=4 * 2**30)
        return demand

    with patch.object(Reservations, "estimate", refuse_second), pytest.raises(AdmissionError, match="memory"):
        _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    assert [event["run_id"] for event in events if event["state"] == "committed"] == [2, 6]
    assert [event["run_id"] for event in events if event["state"] == "resource_deferred"] == [2, 6]
    assert [event["run_id"] for event in events if event["state"] == "incomplete"] == [2, 6]
    assert not any(event["state"] in ("completed", "finalized") for event in events)
    assert events[-1]["state"] == "cleanup"
    assert not list(source.parent.rglob("FeatureSource_*"))
    _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    assert [(e["run_id"], e["inline"]) for e in events if e["state"] == "reserved"] == [(2, True), (6, True)]
    assert [e["run_id"] for e in events if e["state"] == "fit"] == [2, 6]
    assert [e["run_id"] for e in events if e["state"] == "finalized"] == [2, 6]
    fits = [e["resources"]["details"] for e in events if e["state"] == "phase_granted" and e["train_rows"]]
    assert [fit["synthetic_quota"] for fit in fits] == [24, 24]
    assert all(fit["quota_source"] == "observed" for fit in fits)


def test_preflight_refuses_empty_storage_before_read(inputs, monkeypatch):
    """Reject a full snapshot filesystem without opening a CSV or starting a worker."""
    from utils.stacking import run_resources
    from utils.stacking.run_budget import AdmissionError

    cfg, source, _ = inputs
    monkeypatch.setattr(run_resources, "probe", lambda *args: run_scheduler.RunBudget(2**31, 0, 1))
    with patch.object(pd, "read_csv", side_effect=AssertionError("raw input opened")):
        with pytest.raises(AdmissionError, match="Snapshot disk capacity"):
            _execute(cfg, source, True)


def test_ensemble_projection_keeps_recovered_members_and_scoped_parameters():
    """Use eligible models even after a member's individual result has committed."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from utils.stacking.run_forecast import forecast

    config = stacking.get_default_config()
    config["evaluation"]["n_jobs"] = 1
    feature = "Full Features"
    models = {"KNN": KNeighborsClassifier(n_neighbors=7), "Decision Tree": DecisionTreeClassifier(max_depth=3)}
    maps = {True: {"__hpo_by_feature__": {feature: models}}}
    common = dict(
        feature_set=feature,
        hyperparameters_enabled=True,
        augmentation_ratio=None,
        execution_mode="combined_files",
        expected_n_features=3,
    )
    tasks: list[dict] = [dict(common, classifier_name=name) for name in ("KNN", "StackingClassifier")]
    summary = dict(
        dataset="fixture",
        run=2,
        eligible=2,
        planned_recovered=1,
        pending=1,
        unresolved=0,
        incompatible_tasks=0,
        plan_complete=True,
    )
    result = forecast(
        summary,
        [{"status": "recovered"}, {"status": "pending"}],
        tasks,
        maps,
        list("abc"),
        100,
        ["A", "B"],
        config,
        stacking,
    )
    assert list(tasks[-1]["ensemble_parameters"]) == ["KNN"]
    assert tasks[-1]["ensemble_parameters"]["KNN"]["n_neighbors"] == 7
    assert result.candidates[0].details["model_workspace_bytes"]["meta_probabilities"] == 80 * 2 * 8 * 2


def test_fit_grant_excludes_materialized_arrays_without_crediting_them_again(tmp_path):
    """A selected-feature spill has already reduced free space at the handoff."""
    from utils.stacking.run_budget import RunTask, decide, observed_scratch
    from utils.stacking.run_demand import estimate_fit
    from utils.stacking.run_resources import Reservations

    demand = estimate_fit(
        {
            "classifier_name": "KNN",
            "feature_set": "PCA Components",
            "expected_n_features": 4,
            "augmentation_ratio": 0.5,
        },
        rows=2000,
        width=12,
        classes=2,
        synthetic_rows=1000,
        disk_backed=True,
        config={"stacking": {"memory_management": {"spill_min_array_nbytes": 0}}},
    )
    assert demand.details["spill_disk_bytes"] > 0
    grant = Reservations.phase(demand)
    assert grant.scratch_bytes == demand.details["output_bytes"] < demand.fit_scratch_bytes
    task = RunTask(2, None, grant.private_bytes, grant.scratch_bytes, details=grant.details)
    path = tmp_path / "run-2"
    path.mkdir()
    (path / "split.joblib").write_bytes(bytes(8192))
    assert observed_scratch(tmp_path, task) == 0
    capacity = run_scheduler.RunBudget(grant.private_bytes, 0, 1, output_bytes=grant.scratch_bytes)
    assert decide(task, budget=capacity)["allowed"]


def test_selected_notifications_are_owned_and_correlated(inputs, monkeypatch, capfd):
    """One parent acknowledges distinct sparse evaluator notices, including after inline recovery."""
    from utils.stacking.run_context import current, telegram_message, RunContext
    from utils.stacking.run_sinks import contextual_streams

    cfg, source, _ = inputs
    cfg["telegram"]["enabled"] = True
    notices: list[tuple[RunContext, str]] = []
    owner = os.getpid()

    def accept(bot, messages, *args, **kwargs):
        assert os.getpid() == owner
        value = current()
        assert value is not None
        lines = [messages] if isinstance(messages, str) else messages
        notices.extend((value, telegram_message(line)) for line in lines)
        return True

    monkeypatch.setattr(stacking, "TELEGRAM_BOT", object())
    monkeypatch.setattr(stacking, "_accept_telegram_message", accept)
    monkeypatch.setattr(stacking, "_send_telegram_message", accept)
    cfg["stacking"]["augmentation_ratios"] = [0.25]
    with contextual_streams():
        _execute(cfg, source, True)
    output = capfd.readouterr().out
    events = _events(output)
    fits = Counter((e["run_id"], e["identity"]) for e in events if e["state"] == "fit")
    assert len(fits) == 4
    shared = [event for event in events if event["scope"] == "shared"]
    assert {"original_ready", "cleanup", "preflight"} <= {event["state"] for event in shared}
    assert all(
        event["mode"] == "combined_files" and event["dataset"] and event["selected_ids"] == [2, 6] for event in shared
    )
    active = set()
    for event in events:
        if event["state"] == "active":
            active.add(event["run_id"])
        if event["state"] in ("completed", "deferred"):
            active.discard(event["run_id"])
        if event["state"] in ("reserved", "phase_granted"):
            assert event["resources"]["active_workers"] == len(active)
    plans = [(ctx.run_id, line) for ctx, line in notices if "Planning combined files evaluation" in line]
    assert [run for run, _ in plans] == [2, 6]
    for run, line in plans:
        assert f"Experiment Run: {run} | [PLANNING]" in line
        assert f"[RUN {run}][PLANNING]" in output
        assert f"[RUN {run}][EVALUATION]" in output
    starts = [(ctx.run_id, ctx.identity) for ctx, line in notices if "[TRAINING START]" in line]
    assert any("[ACTIVE] | Dataset: fixture | combined_files | " in line for _, line in notices)
    assert Counter(starts) == fits
    assert all(" | Dataset: fixture | combined_files | " in line for ctx, line in notices if ctx.identity)
    assert current() is None

    notices.clear()
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"]["enabled_classifiers"].append("KNN")
    with contextual_streams():
        _execute(cfg, source, True)
    grants = [e for e in _events(capfd.readouterr().out) if e["state"] == "phase_granted"]
    assert grants and all(e["resources"]["active_workers"] == 1 for e in grants)
    inline = [ctx for ctx, line in notices if "[TRAINING START]" in line]
    resumed = [line for _, line in notices if "[TRAINING START]" in line]
    assert all("ETA Pending Run Experiments:" in line for line in resumed)
    assert [line.split("Local combination: ")[1].split(" |")[0] for line in resumed] == ["3/4", "4/4"]
    assert [(ctx.run_id, ctx.role) for ctx in inline] == [(6, "Inline")] * 2
    assert current() is None


def _deny(monkeypatch, predicate, *, preparation=False, reason="memory"):
    """Change only a bound, never mock the admission result, fit, lock or cache."""
    from dataclasses import replace
    from utils.stacking.run_resources import Reservations

    base = Reservations.estimate

    def estimate(self, key, *measurements):
        demand = base(self, key, *measurements)
        if bool(measurements) != preparation and predicate(self.grid, key):
            if preparation:
                return replace(demand, preparation_bytes=4 * 2**30)
            if reason == "unknown":
                return replace(demand, details={**demand.details, "confidence": "unknown"})
            return replace(demand, fit_bytes=4 * 2**30)
        return demand

    monkeypatch.setattr(Reservations, "estimate", estimate)


@pytest.mark.parametrize("ratio", [None, 0.25, 0.5])
def test_only_unaffordable_group_is_deferred(inputs, monkeypatch, capfd, ratio):
    """Defer only the group that exceeds the available budget."""
    from utils.stacking.run_budget import AdmissionError

    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"].update(
        augmentation_ratios=[0.25, 0.5],
        enabled_classifiers=["Decision Tree", "KNN"],
        sort_pending_by_elapsed_time=False,
    )
    _deny(monkeypatch, lambda grid, key: key[2] == ratio, preparation=True)
    with pytest.raises(AdmissionError, match="Pending: 2"):
        _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    deferred = [event for event in events if event["state"] == "resource_deferred"]
    assert {event["phase_key"][-1] for event in deferred} == {"Decision Tree", "KNN"}
    assert all(e["attempt"] == 2 and e["phase_key"][2] == ratio and e["phase"] == "prepare" for e in deferred)
    assert sum(e["state"] == "resource_retry" for e in events) == 1
    assert sum(e["state"] == "fit" for e in events) == 4
    assert sum(e["state"] == "committed" for e in events) == 4
    assert not any(e["state"] in {"completed", "finalized"} for e in events)
    (cache,) = source.parent.rglob("Cache*Run_6.csv")
    assert len(pd.read_csv(cache)) == 4


def test_partial_single_identity_keeps_ensemble_plan_and_replays_scientifically(inputs, monkeypatch, capfd):
    """An unavailable standalone member remains part of a feasible ensemble."""
    from utils.stacking.run_budget import AdmissionError

    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"].update(enabled_classifiers=["Decision Tree", "KNN"], sort_pending_by_elapsed_time=False)
    cfg["stacking"]["methods"].update(augmentation=False, stacking=True)
    _execute(cfg, source, True)
    capfd.readouterr()
    (cache,) = source.parent.rglob("Cache*Run_6.csv")
    baseline = pd.read_csv(cache)
    assert len(baseline) == 3
    cache.unlink()
    Path(str(cache) + ".bak").unlink()
    with monkeypatch.context() as scoped:
        _deny(scoped, lambda grid, key: key[-1] == "Decision Tree")
        with pytest.raises(AdmissionError, match="Pending: 1"):
            _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    assert [json.loads(e["identity"])[-1] for e in events if e["state"] == "committed"] == ["KNN", "StackingClassifier"]
    (deferred,) = [e for e in events if e["state"] == "resource_deferred"]
    assert deferred["attempt"] == 2 and deferred["run_id"] == 6 and deferred["phase"] == "fit"
    assert deferred["resources"]["required_memory_bytes"] > deferred["resources"]["available_memory_bytes"]
    assert not any(e["state"] == "fit" and e["identity"] == deferred["identity"] for e in events)
    (plan,) = source.parent.rglob("*.plan_meta.json")
    records = json.loads(plan.read_text())["records"]
    assert len([row for row in records if not row["skip"]]) == 3
    assert any(row["cache_identity"] == json.loads(deferred["identity"]) and not row["skip"] for row in records)
    assert len(pd.read_csv(cache)) == 2
    _execute(cfg, source, True)
    replay = _events(capfd.readouterr().out)
    assert [e["identity"] for e in replay if e["state"] == "fit"] == [deferred["identity"]]
    assert any(e["state"] == "finalized" and e["verified"] == 3 and not e["pending"] for e in replay)
    restored = pd.read_csv(cache)
    cols = [
        "model_name",
        "n_samples_train",
        "n_samples_test",
        "accuracy",
        "weighted_f1_score",
        "per_class_f1_scores",
        "features_list",
        "hyperparameters",
    ]
    pd.testing.assert_frame_equal(
        baseline[cols].sort_values("model_name").reset_index(drop=True),
        restored[cols].sort_values("model_name").reset_index(drop=True),
        check_exact=True,
    )


def test_incomplete_plan_rejects_stale_dashboard_metrics_until_resume(inputs, monkeypatch, capfd):
    """A prior compatible lookup key does not prove completion for a larger population."""
    from Dashboards.research.methodology_coverage import reconcile_plan
    from Dashboards.research.runtime_coverage import runtime_coverage
    from utils.stacking.run_budget import AdmissionError

    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"]["methods"]["augmentation"] = False
    cfg["stacking"]["cache_statistics"]["enabled"] = True
    _execute(cfg, source, True)
    capfd.readouterr()
    (cache,) = source.parent.rglob("Cache*Run_6.csv")
    (observations,) = source.parent.rglob("Observations.csv")
    (plan,) = source.parent.rglob("*.plan_meta.json")
    original_cache = cache.read_bytes()
    original_report = observations.read_bytes()

    def check_snapshot(pending):
        snapshot = json.loads(plan.read_text())
        (record,) = [row for row in snapshot["records"] if not row["skip"]]
        assert ("resource_pending" in record) is pending
        frame = pd.read_csv(observations, dtype=str, keep_default_na=False)
        matrix = runtime_coverage(snapshot, frame, str(plan), str(observations))
        assert matrix.status.tolist() == ["pending" if pending else "completed"]
        report = reconcile_plan(snapshot, frame.to_dict("records"), source_path=str(observations))
        assert report["eligible"] == 1 and report["completed_eligible"] == int(not pending)

    check_snapshot(False)
    pd.concat([pd.read_csv(source)] * 2, ignore_index=True).to_csv(source, index=False)
    with monkeypatch.context() as scoped:
        _deny(scoped, lambda *_: True)
        with pytest.raises(AdmissionError, match="Pending: 1"):
            _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    (partial,) = [e for e in events if e["state"] == "incomplete"]
    assert partial["verified"] == 0 and partial["dashboard_plan_published"] is True
    assert cache.read_bytes() == original_cache and observations.read_bytes() == original_report
    check_snapshot(True)
    _execute(cfg, source, True)
    assert sum(e["state"] == "committed" for e in _events(capfd.readouterr().out)) == 1
    check_snapshot(False)


def test_concurrent_commit_supersedes_persistent_refusal(inputs, monkeypatch, capfd):
    """Honor a concurrently committed result despite a persistent refusal."""
    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"]["methods"].update(augmentation=False)
    _execute(cfg, source, True)
    capfd.readouterr()
    (cache,) = source.parent.rglob("Cache*Run_6.csv")
    backup = Path(str(cache) + ".bak")
    committed = cache.read_bytes()
    cache.unlink()
    backup.unlink()
    _deny(monkeypatch, lambda *_: True)
    write = run_dispatch.write_event

    def deliver(event):
        write(event)
        if event["state"] == "isolation_denied":
            cache.write_bytes(committed)
            backup.write_bytes(committed)

    monkeypatch.setattr(run_dispatch, "write_event", deliver)
    _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    (finalized,) = [event for event in events if event["state"] == "finalized"]
    assert finalized["verified"] == finalized["recovered"] == 1
    assert finalized["committed"] == 0
    assert not any(event["state"] in {"resource_deferred", "fit", "committed", "incomplete"} for event in events)


@pytest.mark.parametrize("failure", ["corrupt", "publish", "probe", "cancel"])
def test_unrelated_failures_never_become_deferrals(inputs, monkeypatch, capfd, failure):
    """Propagate failures unrelated to resource admission."""
    from utils.stacking.run_budget import AdmissionError

    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {2: 1}
    cfg["stacking"]["methods"].update(augmentation=False)
    write = run_dispatch.write_event

    def deliver(event):
        if failure == "publish" and event["state"] == "resource_deferred":
            raise OSError("evidence-write")
        if failure == "corrupt" and event["state"] == "resource_retry":
            source.write_text("changed\n")
        write(event)

    monkeypatch.setattr(run_dispatch, "write_event", deliver)
    if failure in ("probe", "cancel"):

        def evaluate(task):
            if failure == "cancel":
                raise KeyboardInterrupt
            raise AdmissionError("unrelated scientific refusal")

        monkeypatch.setattr(run_dispatch, "_evaluate", evaluate)
    else:
        _deny(monkeypatch, lambda *_: True)
    errors = {"corrupt": RuntimeError, "publish": OSError, "probe": AdmissionError, "cancel": KeyboardInterrupt}
    with pytest.raises(errors[failure]):
        _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    assert not any(
        event["state"] in {"fit", "committed", "resource_deferred", "incomplete", "finalized"} for event in events
    )
    assert not list(source.parent.rglob("FeatureSource_*"))


def test_transient_isolated_pressure_gets_one_fresh_retry(inputs, monkeypatch, capfd):
    """Retry isolated transient pressure once with a fresh estimate."""
    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {2: 1}
    cfg["stacking"]["methods"].update(augmentation=False)
    denials = iter([True, False])
    _deny(monkeypatch, lambda *_: next(denials))
    _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    counts = Counter(event["state"] for event in events)
    assert (
        counts["phase_denied"]
        == counts["resource_retry"]
        == counts["fit"]
        == counts["committed"]
        == counts["finalized"]
        == 1
    )
    assert not counts["resource_deferred"] and not counts["incomplete"]


def test_real_main_reports_partial_across_separate_files(inputs, monkeypatch, capfd):
    """Report partial completion across independent input files."""
    from unittest.mock import Mock
    from utils.stacking.run_context import current, telegram_message
    from utils.stacking.run_outcome import PartialExit

    cfg, source, _ = inputs
    second = source.with_name("other.csv")
    second.write_bytes(source.read_bytes())
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"]["methods"].update(augmentation=False)
    cfg["execution"].update(execution_mode="separate_files", dataset_path=None, test_data_augmentation=False)
    cfg["dataset"] = {"datasets": {"fixture": [str(source.parent)]}}
    cfg["memory_watcher"]["enabled"] = False
    cfg["stacking"]["combined_files_evaluation"] = False
    _deny(monkeypatch, lambda grid, key: grid.tasks[0]["dataset"] == str(source), reason="unknown")
    monkeypatch.setattr(stacking, "determine_files_to_process", lambda *args, **kwargs: [str(source), str(second)])
    monkeypatch.setattr(stacking, "acquire_model_retention_session_lock", Mock())
    monkeypatch.setattr(stacking, "setup_telegram_bot", Mock())
    monkeypatch.setattr(stacking.telegram_module, "EXECUTION_ID", None)
    monkeypatch.setattr(stacking, "TELEGRAM_BOT", Mock())
    monkeypatch.setattr(stacking, "set_threads_limit_based_on_ram", Mock())
    monkeypatch.setattr(stacking, "log_resolved_configuration", Mock())
    monkeypatch.setattr(stacking, "record_recovery_completion", Mock(side_effect=AssertionError("false completion")))
    monkeypatch.setattr(stacking, "_accept_telegram_message", Mock(return_value=True))
    notices: list[tuple[int, str]] = []

    def send(bot, messages, *args, **kwargs):
        ctx = current()
        if ctx and isinstance(messages, str):
            notices.append((ctx.run_id, telegram_message(messages)))

    monkeypatch.setattr(stacking, "_send_telegram_message", send)
    with pytest.raises(PartialExit) as caught:
        stacking.main(config=cfg)
    assert caught.value.code == 3
    output = capfd.readouterr().out
    events = _events(output)
    assert "Program finished." not in output
    assert [e["dataset"] for e in events if e["state"] == "incomplete"] == [str(source)]
    assert [e["dataset"] for e in events if e["state"] == "finalized"] == [str(second)]
    assert [e["dataset"] for e in events if e["state"] == "committed"] == [str(second)]
    (partial,) = [e for e in events if e["state"] == "partial"]
    assert partial["committed"] == 1 and partial["recovered"] == 0
    assert partial["eligible"] == 2 and partial["verified"] == partial["pending"] == partial["unsupported"] == 1
    assert any("[INCOMPLETE] | Dataset: fixture | separate_files | " in text for _, text in notices)
    assert any(run == 6 and "Experiment Run: 6" in text and "Pending: 1" in text for run, text in notices)
    assert any(run == 0 and "Incomplete Stacking execution" in text and "Verified: 1" in text for run, text in notices)
    assert not any("Finished Classifiers" in text for _, text in notices)


def test_spawned_refusal_only_affects_the_matching_run(inputs, monkeypatch, capfd):
    """Limit a spawned refusal to the affected run."""
    from utils.stacking.run_budget import AdmissionError

    cfg, source, _ = inputs
    cfg["stacking"]["methods"].update(augmentation=False)
    _deny(monkeypatch, lambda grid, key: grid.tasks[0]["experiment_run"] == 2)
    with pytest.raises(AdmissionError, match="Verified: 1"):
        _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    assert sorted(e["run_id"] for e in events if e["state"] == "active" and e["role"] == "Evaluator") == [2, 6]
    for state in ("fit", "committed", "completed", "finalized"):
        assert [e["run_id"] for e in events if e["state"] == state] == [6]
    for state in ("resource_retry", "resource_deferred", "incomplete"):
        assert [e["run_id"] for e in events if e["state"] == state] == [2]
    assert not list(source.parent.rglob("Cache*Run_2.csv"))


def test_lost_commit_on_retry_is_fatal(inputs, monkeypatch, capfd):
    """Fail if a verified commit disappears during a retry."""
    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"].update(augmentation_ratios=[0.25], sort_pending_by_elapsed_time=False)
    _deny(monkeypatch, lambda grid, key: key[2] == 0.25)
    write = run_dispatch.write_event

    def lose_commit(event):
        write(event)
        if event["state"] == "resource_retry":
            (cache,) = source.parent.rglob("Cache*Run_6.csv")
            cache.unlink()
            Path(str(cache) + ".bak").unlink()

    monkeypatch.setattr(run_dispatch, "write_event", lose_commit)
    with pytest.raises(RuntimeError, match="lost committed cache evidence"):
        _execute(cfg, source, True)
    assert not any(
        e["state"] in {"resource_deferred", "incomplete", "finalized"} for e in _events(capfd.readouterr().out)
    )


@pytest.mark.parametrize("combined", [False, True])
def test_cold_pca_retry_preserves_sibling_and_future_warm_transform(inputs, monkeypatch, request, combined):
    """Compare real KNN input, predictions and RNG consumption across a denied earlier classifier."""
    import shutil

    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier

    from utils.stacking.run_budget import AdmissionError

    state = np.random.get_state()
    request.addfinalizer(lambda: np.random.set_state(state))
    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"].update(enabled_classifiers=["Logistic Regression", "KNN"], sort_pending_by_elapsed_time=False)
    cfg["stacking"]["methods"].update(augmentation=False, feature_selection=True)
    cfg["stacking"]["feature_sets_config"].update(use_full=False, use_pca=True)
    rng = np.random.default_rng(9876)
    frame = pd.DataFrame(rng.standard_normal((800, 96)), columns=[f"f{i}" for i in range(96)])
    frame["Label"] = [0, 1] * 400
    frame.to_csv(source, index=False)
    table = source.parent / "Feature_Analysis/PCA/PCA_Results.csv"
    table.parent.mkdir(parents=True)
    table.write_text("n_components,cv_f1_score\n7,0.9\n")
    seen, predictions, transforms = [], [], []
    fit, predict, transform = KNeighborsClassifier.fit, KNeighborsClassifier.predict, PCA.transform

    def record_fit(self, X, y):
        seen.append(X.tobytes())
        return fit(self, X, y)

    def record_predictions(self, X):
        result = predict(self, X)
        predictions.append(result.tobytes())
        return result

    def record_transform(self, X):
        result = transform(self, X)
        if len(X) == 640:
            transforms.append(result.tobytes())
        return result

    monkeypatch.setattr(KNeighborsClassifier, "fit", record_fit)
    monkeypatch.setattr(KNeighborsClassifier, "predict", record_predictions)
    monkeypatch.setattr(PCA, "transform", record_transform)
    np.random.seed(32)
    _execute(cfg, source, combined)
    expected = pickle.dumps(np.random.get_state())
    shutil.rmtree(source.parent / "Stacking")
    np.random.seed(32)
    with monkeypatch.context() as denied:
        _deny(denied, lambda grid, key: key[-1] == "Logistic Regression")
        with pytest.raises(AdmissionError):
            _execute(cfg, source, combined)
    assert len(seen) == 2 and seen[0] == seen[1]
    assert len(predictions) == 2 and predictions[0] == predictions[1]
    assert pickle.dumps(np.random.get_state()) == expected
    assert not transforms
    shutil.rmtree(source.parent / "Stacking/Cache_Results")
    with patch.object(PCA, "fit_transform", side_effect=AssertionError("unexpected cold fit")) as cold:
        _execute(cfg, source, combined)
    cold.assert_not_called()
    assert len(seen) == 3 and transforms == [seen[2]]


def _pca_worker(directory, retry):
    """Verify a real randomized SVD with different caller RNG state on a spawned retry."""
    from sklearn.decomposition import PCA

    from utils.stacking.pca_replay import ColdProjection, replay_scope, select_group

    data = np.random.default_rng(14).standard_normal((64, 8))
    state = np.random.get_state()
    try:
        np.random.seed(11 if retry else 32)
        np.random.normal()  # Include a cached Gaussian as well as the generator and position.
        initial = pickle.dumps(np.random.get_state())
        with replay_scope(directory, 6):
            select_group(("PCA Components", False, None))
            projection = ColdProjection({"source": "flows"})
            assert projection.retry is retry
            model = PCA(3, svd_solver="randomized")
            train = projection.fit_transform(model, data)
            assert model.get_params()["random_state"] is None
            projection.verify(model, train, model.transform(data[:3]))
            assert (pickle.dumps(np.random.get_state()) == initial) is retry
        assert ColdProjection(None).path is None
    finally:
        np.random.set_state(state)


def test_spawned_pca_retry_validates_run_group_and_projection(tmp_path):
    """A retry can change process without borrowing another ratio, HP mode or run's cold fit."""
    import multiprocessing

    from utils.stacking.pca_replay import RECORD_BYTES, ColdProjection, replay_scope, select_group

    _pca_worker(tmp_path, False)
    (path,) = tmp_path.iterdir()
    assert 0 < path.stat().st_size <= RECORD_BYTES
    child = multiprocessing.get_context("spawn").Process(target=_pca_worker, args=(tmp_path, True))
    child.start()
    try:
        child.join(60)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.terminate()
            child.join()
        child.close()
    for run, hp, ratio in [(6, True, None), (6, False, 0.25), (2, False, None)]:
        with replay_scope(tmp_path, run):
            select_group(("PCA Components", hp, ratio))
            assert not ColdProjection({"source": "flows"}).retry
    with pytest.raises(RuntimeError, match="identity changed"), replay_scope(tmp_path, 6):
        select_group(("PCA Components", False, None))
        ColdProjection({"source": "other"})
    evidence = json.loads(path.read_bytes())
    evidence["fingerprint"] = "invalid"
    path.write_text(json.dumps(evidence))
    with pytest.raises(RuntimeError, match="projection changed"):
        _pca_worker(tmp_path, True)
    path.write_text("{")
    with pytest.raises(RuntimeError, match="integrity"):
        _pca_worker(tmp_path, True)


@pytest.mark.parametrize("augmented_first", [False, True])
def test_isolated_original_does_not_reserve_unopened_candidate_pool(inputs, monkeypatch, capfd, augmented_first):
    """A blocked augmented group must not deny the feasible original in either order."""
    from utils.stacking.run_budget import AdmissionError

    cfg, source, synthetic = inputs
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"].update(augmentation_ratios=[0.25], sort_pending_by_elapsed_time=False)
    # Exercise memory admission with a valid pool of distinct synthetic rows.
    pool = pd.concat([pd.read_csv(synthetic)] * 250, ignore_index=True)
    pool["a"] = np.random.default_rng(79).standard_normal(len(pool))
    assert not pool.duplicated().any()
    pool.to_csv(synthetic, index=False)
    if augmented_first:
        normal = run_dispatch.Scope._pending

        def augmented(self, run):
            return sorted(normal(self, run), key=lambda key: key[2] is None)

        monkeypatch.setattr(run_dispatch.Scope, "_pending", augmented)
    monkeypatch.setattr(run_scheduler, "_budget", lambda *a: run_scheduler.RunBudget(2**20, 2**31, 2))
    with pytest.raises(AdmissionError, match="Pending: 1"):
        _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    assert [e["phase_key"][2] for e in events if e["state"] == "resource_deferred"] == [0.25]
    assert [
        e["resources"]["details"]["synthetic_rows"]
        for e in events
        if e["state"] == "phase_granted" and e["phase"] == "fit"
    ] == [None]
    assert sum(e["state"] == "committed" for e in events) == 1


def _hold_prediction(release, task):
    """Hold a real fitted model until the peer has durably filled a different hole."""
    predict = stacking.predict_knn

    def wait_for_peer(*args, **kwargs):
        if task.run_id == 1 and not release.wait(30):
            raise TimeoutError("No peer commit during prediction")
        return predict(*args, **kwargs)

    with patch.object(stacking, "predict_knn", wait_for_peer):
        run_dispatch._evaluate(task)


@pytest.mark.parametrize("blocked_head", [False, True])
def test_prediction_admits_peer_with_independent_holes(inputs, monkeypatch, capfd, blocked_head):
    """Only a verified shared training buffer can fit the second preparation under this ceiling."""
    from functools import partial
    import multiprocessing as mp

    cfg, source, synthetic = inputs
    cfg["stacking"].update(enabled_classifiers=["KNN"], experiment_runs=5, augmentation_ratios=[0.25, 0.5])
    for path in (source, synthetic):
        frame = pd.read_csv(path)
        for i in range(17):
            frame.insert(0, f"x{i}", frame.a + i)
        frame.to_csv(path, index=False)
    expected = {}
    for run in (1, 2):
        cfg["evaluation"]["experiment_run_workers"] = {run: 1}
        _execute(cfg, source, True)
        (cache,) = source.parent.rglob(f"Cache*Run_{run}.csv")
        expected[cache] = pd.read_csv(cache)
        rows = pd.read_csv(cache, dtype=str, keep_default_na=False)
        for path in (cache, Path(str(cache) + ".bak")):
            rows.iloc[[1, 0] if run == 1 else [2 if blocked_head else 1]].to_csv(path, index=False)
    capfd.readouterr()
    cfg["evaluation"]["experiment_run_workers"] = {1: 1, 2: 1}
    if blocked_head:
        # The first missing group has a preparation peak above the shared budget.
        from dataclasses import replace
        from utils.stacking.run_resources import Reservations

        estimate = Reservations.estimate

        def costly_original(self, key, *args):
            demand = estimate(self, key, *args)
            if stacking.get_current_experiment_run(self.grid.config) == 2 and key[2] is None:
                return replace(demand, preparation_bytes=2**30)
            return demand

        monkeypatch.setattr(Reservations, "estimate", costly_original)
    release = mp.get_context("spawn").Event()
    events: list[dict] = []

    def schedule(tasks, evaluate, **options):
        first, second = tasks
        peer = min(
            [second.private_bytes + second.resident_bytes]
            + [proposal.private_bytes + proposal.resident_bytes for _, proposal, _ in options["alternatives"](second)]
        )
        fit = first.phases[first.payload.pending[0]].private_bytes
        ceiling = max(first.private_bytes + first.resident_bytes, fit)
        sink = options["on_event"]

        def observe(event):
            nonlocal ceiling
            events.append(event)
            sink(event)
            if event["state"] == "phase_granted" and event["phase"] == "fit" and event["run_id"] == 1:
                if not blocked_head:
                    ceiling = event["resources"]["private_bytes"] + peer - 1
            if blocked_head and event["state"] == "prediction" and event["run_id"] == 1:
                ceiling = 2**29
            if not blocked_head and event["state"] == "reserved" and event["run_id"] == 2:
                ceiling = 2**31
            if event["state"] == "committed":
                for cache in expected:
                    with stacking.cache_file_lock(str(cache), exclusive=False):
                        rows = pd.read_csv(cache)
                        assert rows.augmentation_ratio.tolist() == sorted(rows.augmentation_ratio)
                        assert cache.read_bytes() == Path(str(cache) + ".bak").read_bytes()
                if event["run_id"] == 2:
                    ceiling = 2**31
                    release.set()

        options["on_event"] = observe
        monkeypatch.setattr(run_scheduler, "_budget", lambda *args: run_scheduler.RunBudget(ceiling, 2**31, 2))
        monkeypatch.setattr(run_scheduler, "_interpreter_bytes", lambda: 0)
        run_scheduler.execute_runs(tasks, partial(_hold_prediction, release), **options)

    monkeypatch.setattr(run_dispatch, "execute_runs", schedule)
    _execute(cfg, source, True)
    fits = [e for e in events if e["state"] == "fit"]
    assert Counter(e["run_id"] for e in fits) == {1: 1, 2: 2}
    assert len({e["pid"] for e in fits}) == (3 if blocked_head else 2)
    ratios = [
        e["phase_key"][2] for e in events if e["state"] == "phase_granted" and e["phase"] == "fit" and e["run_id"] == 2
    ]
    assert ratios == ([0.25, None] if blocked_head else [None, 0.5])
    assert sum(event["state"] == "backfill" for event in events) == int(blocked_head)

    def position(run, state):
        return next(i for i, event in enumerate(events) if event["run_id"] == run and event["state"] == state)

    prediction = position(1, "prediction")
    assert events[prediction]["shared_input_bytes"] == 144 * 20 * 8
    assert prediction < position(2, "reserved") < position(2, "committed") < position(1, "metrics")
    assert set(source.parent.rglob("Cache*Run_*.csv")) == set(expected)
    for cache, baseline in expected.items():
        actual = pd.read_csv(cache)
        assert cache.read_bytes() == Path(str(cache) + ".bak").read_bytes()
        fields = [
            c for c in baseline.columns.tolist() if c not in ("experiment_id", "Hardware") and not c.endswith("_time_s")
        ]
        pd.testing.assert_frame_equal(actual[fields], baseline[fields], check_exact=True)


def test_shared_training_input_requires_direct_evidence(tmp_path):
    """Copies, conversions and later snapshots retain the complete estimate."""
    from sklearn.neighbors import KNeighborsClassifier
    from utils.stacking.individual_evaluation import _shared_input
    from utils.stacking.run_artifacts import evaluating_run

    train = np.arange(400, dtype=float).reshape(20, 20)
    test = train[:3].copy()
    model = KNeighborsClassifier().fit(train, np.arange(20) % 2)
    assert not _shared_input(model, train, test, {})
    with evaluating_run(tmp_path):
        assert _shared_input(model, train, test, {})
        assert not _shared_input(model, train.copy(), test, {})
        assert not _shared_input(model, train, np.asfortranarray(test), {})
        assert not _shared_input(model, train, test.astype("float32"), {})
        assert not _shared_input(model, train, test, {"explainability": {"enabled": True}})


def test_restart_after_verified_write_before_notification(inputs, capfd):
    """The durable pair remains authoritative if the evaluator never reports its commit."""
    cfg, source, _ = inputs
    cfg["evaluation"]["experiment_run_workers"] = {2: 1}
    cfg["stacking"].update(augmentation_ratios=[0.25], sort_pending_by_elapsed_time=False)
    with patch.object(run_scheduler, "report_commit", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        _execute(cfg, source, True)
    interrupted = _events(capfd.readouterr().out)
    (cache,) = source.parent.rglob("Cache*Run_2.csv")
    assert cache.read_bytes() == Path(str(cache) + ".bak").read_bytes()
    assert pd.read_csv(cache).augmentation_ratio.tolist() == [0.0]
    assert not any(e["state"] == "committed" for e in interrupted)
    _execute(cfg, source, True)
    resumed = _events(capfd.readouterr().out)
    assert [e["phase_key"][2] for e in resumed if e["state"] == "phase_granted" and e["train_rows"]] == [0.25]
    assert pd.read_csv(cache).augmentation_ratio.tolist() == [0.0, 0.25]


@pytest.mark.parametrize("barrier", ["PCA Components", "LSTM", "StackingClassifier", None])
def test_backfill_candidates_preserve_dependencies_and_bound_lookahead(barrier):
    """A coupled group ends the search. Unseeded and unsupported estimators cannot jump the queue."""
    from unittest.mock import Mock

    from utils.stacking.grid_planning import GridPlan

    pending: GridPlan = [
        ("GA Features", False, None, name) for name in ("XGBoost", "KNN", "Decision Tree", "Random Forest")
    ]
    pending.extend(("Full Features", False, i / 10, "KNN") for i in range(1, 8))
    members = {}
    if barrier == "PCA Components":
        pending[4] = (barrier, False, None, "KNN")
    elif barrier:
        pending[4] = (*pending[4][:3], barrier)
        if barrier == "StackingClassifier":
            members[pending[4][:3]] = ("KNN",)
    tasks: dict = {key: {} for key in pending}
    tasks[pending[0]]["resource_parameters"] = {"random_state": 42}
    work = Mock(spec=run_dispatch.Evaluation, pending=pending, members=members)
    eligible = list(run_dispatch._independent_candidates(work, tasks))
    assert eligible == pending[:2] + ([] if barrier else pending[4:9])


@pytest.mark.parametrize("mode", ["separate_files", "combined_files", "both"])
def test_resolved_dataset_follows_dispatch(inputs, monkeypatch, mode):
    """A CLI directory override owns every file and both concrete execution modes."""
    from types import SimpleNamespace

    from utils.stacking.cli_config import apply_execution_overrides
    from utils.stacking.run_context import current, telegram_message

    cfg, source, _ = inputs
    cfg["dataset"] = {"datasets": {"Ignored": ["elsewhere"]}}
    cfg["evaluation"]["experiment_run_workers"] = {2: 1}
    cfg["stacking"]["methods"]["augmentation"] = False
    cfg["telegram"]["enabled"] = True
    other = source.with_name("attack.csv")
    other.write_bytes(source.read_bytes())
    args = SimpleNamespace(
        dataset_path=str(source.parent), both=mode == "both", combined_files_flag=mode != "separate_files"
    )
    apply_execution_overrides(cfg, args)
    resolved = stacking.validate_and_resolve_dataset_path(cfg["execution"]["dataset_path"], cfg)
    assert list(resolved) == ["CICDDoS2019"]
    headers = []
    original = stacking.orchestrate_all_combinations
    files = []

    def track(file, **kwargs):
        files.append(Path(file).name)
        return original(file, **kwargs)

    monkeypatch.setattr(stacking, "orchestrate_all_combinations", track)

    def capture(*args, **kwargs):
        context = current()
        if context and context.identity:
            headers.append(telegram_message(""))
        return True

    monkeypatch.setattr(stacking, "TELEGRAM_BOT", object())
    monkeypatch.setattr(stacking, "_accept_telegram_message", capture)
    monkeypatch.setattr(stacking, "_send_telegram_message", capture)
    for name, paths in resolved.items():
        stacking.process_dataset_paths(name, paths, config=cfg)
    expected = ["separate_files", "combined_files"] if mode == "both" else [mode]
    assert sorted(files) == ([] if mode == "combined_files" else ["attack.csv", "flows.csv"])
    assert list(dict.fromkeys(header.split(" | ")[3] for header in headers)) == expected
    assert all(header.split(" | ")[2] == "Dataset: CICDDoS2019" for header in headers)
    assert current() is None


def _render_worker_notice(task):
    from utils.stacking.run_context import current, scope, task_scope, telegram_message

    assert current() is None
    with scope(run_id=2, attempt=2, dataset="unrelated"):
        with pytest.raises(ValueError), task_scope(task, None, stacking) as context:
            notice = telegram_message("retry")
            raise ValueError("fixture")
        assert current() is not context
    assert current() is None
    return os.getpid(), context.identity, notice


def test_feature_worker_reuse_keeps_display_metadata_out_of_resume_key(tmp_path, monkeypatch):
    """Send identical combinations through one spawned worker after their original scopes close."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    from utils.stacking.run_context import grid_scope

    monkeypatch.chdir(tmp_path)
    tasks = []
    names = ["LATAM DDoS IoT", "UGR-16"]
    for name in names:
        with grid_scope({"stacking": {"experiment_run": 2}}, True, name, "separate_files"):
            tasks.extend(
                stacking.build_feature_process_plan(
                    [("GA Features", False, None, "KNN")],
                    {"GA Features": {"feature_count": 1, "feature_names": ["x"]}},
                    100,
                    "private/attack.csv",
                    "separate_files",
                    2,
                )
            )
    legacy = dict(tasks[0])
    del legacy["notification_dataset"]
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(_render_worker_notice, [tasks[1], tasks[0], legacy]))
    assert len({pid for pid, _, _ in results}) == 1
    for (_, identity, notice), name in zip(results, [names[1], names[0], "unavailable"], strict=True):
        assert (
            identity.encode()
            == b'["separate_files","Original","original_only","0.0","None","default","GA Features","KNN"]'
        )
        assert (
            notice
            == f"Experiment Run: 2 | [EVALUATION] | Dataset: {name} | separate_files | GA Features | KNN | default"
            " | 0% | Attempt 2 | retry"
        )


@pytest.mark.parametrize("combined", [True, False])
def test_transferred_ranking_parallel_resume(inputs, combined, capfd):
    """Verify the coordinator passes the ordered selection to both runs and cache matching."""
    cfg, source, _ = inputs
    sibling = source.with_name("other.csv")
    sibling.write_bytes(source.read_bytes())
    cfg["stacking"]["methods"].update(feature_selection=True, augmentation=False)
    cfg["stacking"]["feature_sets_config"].update(use_extra_trees=True)
    cfg["execution"]["test_data_augmentation"] = False
    artifact = source.parent / "Feature_Analysis/Extra_Trees/Extra_Trees_Results.csv"
    artifact.parent.mkdir(parents=True)
    ranking = pd.DataFrame(
        dict(
            dataset_path=str(sibling),
            feature_name=["c", "a", "b"],
            importance_rank=[1, 2, 3],
            extra_trees_importance=[0.6, 0.3, 0.1],
            selected=[True, True, False],
        )
    )
    ranking.to_csv(artifact, index=False)

    def execute():
        if combined:
            stacking.execute_combined_files_mode_pipeline([str(source), str(sibling)], "fixture", config=cfg)
        else:
            _execute(cfg, source, False)
        return capfd.readouterr().out

    output = execute()
    assert ("resolution=individual-to-combined" if combined else "resolution=sibling") in output
    caches = sorted(source.parent.rglob("Cache*Run_*.csv"))
    assert len(caches) == 2
    for cache in caches:
        frame = pd.read_csv(cache)
        rows = frame.loc[frame.feature_set == "Extra Trees Features"]
        assert len(rows) == 1
        row = rows.iloc[0]
        assert row.n_features == 2 and json.loads(row.features_list) == ["c", "a"]
    ranking["dataset_path"] = str(source.parent if combined else source)
    ranking.to_csv(artifact, index=False)
    with patch.object(run_dispatch, "execute_runs", side_effect=AssertionError("compatible cache missed")):
        assert "resolution=exact" in execute()
