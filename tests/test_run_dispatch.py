"""Exercise the real selected-run data, planning, transaction and recovery paths."""

from collections import Counter
import json
import os
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import stacking
from utils.stacking import run_dispatch, run_scheduler
from utils.stacking.run_artifacts import preparing_inputs, read_artifact
from utils.stacking.run_inputs import Population, RunView


def _events(output):
    return [json.loads(line.split("[RUN] ", 1)[1]) for line in output.splitlines() if "[RUN] {" in line]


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
    first = caches[0].read_bytes()
    caches[1].unlink()  # The backup alone is authoritative.
    with patch.object(run_dispatch, "execute_runs", side_effect=AssertionError("cached run launched")):
        for _ in range(2):
            _execute(cfg, source, combined)
            recovered = _events(capfd.readouterr().out)
            assert [event["recovered"] for event in recovered if event["state"] == "classified"] == [5, 5]
            assert not any(event["state"] == "synthetic_ready" for event in recovered)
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
    assert [event["run_id"] for event in events if event["state"] == "committed"] == [2]
    assert not any(event["state"] in ("completed", "finalized") for event in events)
    assert events[-1]["state"] == "cleanup"
    assert not list(source.parent.rglob("FeatureSource_*"))
    _execute(cfg, source, True)
    events = _events(capfd.readouterr().out)
    assert [(e["run_id"], e["inline"]) for e in events if e["state"] == "reserved"] == [(2, True), (6, True)]
    assert [e["run_id"] for e in events if e["state"] == "fit"] == [2, 6, 6]
    assert [e["run_id"] for e in events if e["state"] == "finalized"] == [2, 6]
    fits = [e["resources"]["details"] for e in events if e["state"] == "phase_granted" and e["train_rows"]]
    assert [fit["synthetic_quota"] for fit in fits] == [24, 0, 24]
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
    assert Counter(starts) == fits
    assert current() is None

    notices.clear()
    cfg["evaluation"]["experiment_run_workers"] = {6: 1}
    cfg["stacking"]["enabled_classifiers"].append("KNN")
    with contextual_streams():
        _execute(cfg, source, True)
    grants = [e for e in _events(capfd.readouterr().out) if e["state"] == "phase_granted"]
    assert grants and all(e["resources"]["active_workers"] == 1 for e in grants)
    inline = [ctx for ctx, line in notices if "[TRAINING START]" in line]
    assert [(ctx.run_id, ctx.role) for ctx in inline] == [(6, "Inline")] * 2
    assert current() is None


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
