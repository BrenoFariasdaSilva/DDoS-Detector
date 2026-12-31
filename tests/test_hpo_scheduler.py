"""Real child processes, durable recovery, cancellation and shared HPO buffers."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import time

from filelock import FileLock, Timeout
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from utils import hpo_scheduler as scheduler
from utils.hpo_controls import controls
from utils.hpo_features import prepare_dataset, resolve_representation
from utils.hpo_notifications import SearchNotifier, TelegramSettings
from utils.hpo_reporting import Execution, Unit
from utils.hpo_resources import Limits, Request, plan
from utils.hpo_search import preview


@pytest.fixture
def scope(tmp_path, monkeypatch):
    """Keep all durable output in the fixture, retaining the real estimators and scorer."""
    source = tmp_path / "tiny.csv"
    x = np.arange(150)
    pd.DataFrame({"a": x % 3, "b": (x % 3) * 0.25, "label": x % 3}).to_csv(source, index=False)
    data = prepare_dataset(source)
    rep = resolve_representation(data, "full")
    models: dict = {
        "Random Forest": (RandomForestClassifier(random_state=42, bootstrap=False), {}),
        "Decision Tree": (DecisionTreeClassifier(random_state=42), {}),
    }
    plans = {"Random Forest": [{"n_estimators": n} for n in (1, 3, 5)], "Decision Tree": [{"max_depth": 3}]}
    paths = tmp_path / "cache", tmp_path / "models", tmp_path / "results.csv"
    execution = {"classifier_workers": 2, "classifier_cpu_budget": 2}
    config = {"hyperparameters_optimization": {"execution": execution}}
    runtime = SimpleNamespace(
        HPO_RUNTIME_CONFIG=config,
        CURRENT_RUNTIME_PROCESS_NAME="DDoSDetector-Hyperparameters-LATAM",
        LOW_MEMORY=False,
        SVM_MAX_ITER=-1,
        USE_LINEAR_SVC_FOR_LINEAR_KERNEL=False,
        SearchNotifier=SearchNotifier,
        TELEGRAM_BOT=None,
        notify_hpo=lambda _: None,
        compute_metrics_from_predictions=None,
    )
    processes = []
    mappings = []
    launch = scheduler.StudyState.launch

    def record(self, descriptor, study, events):
        launch(self, descriptor, study, events)
        processes.append(self.process)
        mappings.append(descriptor)

    monkeypatch.setattr(scheduler.StudyState, "launch", record)
    lines: list[str] = []

    def run():
        report = Execution(time.monotonic(), "fixture", write=lines.append)
        report.plan([Unit("tiny", source)], ["full"], {k: len(v) for k, v in plans.items()})
        for study in report.studies:
            name = study.name
            report.reconcile(study, preview(data, rep, name, models[name][0], plans[name], paths[0], False, -1))
        try:
            rows = scheduler.run_scope(
                runtime,
                data,
                rep,
                models,
                plans,
                paths,
                "tiny",
                TelegramSettings(),
                "test",
                report,
                0,
                controls(config, models),
                True,
            )
        finally:
            assert all(p.poll() is not None and p.stdin.closed and p.stdout.closed for p in processes)
            assert all(not path.exists() for path in mappings)
        assert report.completed == report.total == 4
        return rows

    return SimpleNamespace(
        models=models,
        run=run,
        lines=lines,
        processes=processes,
        paths=paths,
        execution=execution,
        data=data,
        rep=rep,
        plans=plans,
    )


def test_real_recovery_and_order(scope, monkeypatch, tmp_path):
    """Reuse verified exports without startup and recompute only a removed trial under a new cap."""
    from utils import provenance

    def attempt():
        current = provenance.Attempt(tmp_path / "evidence", "hyperparameters_optimization", Path(__file__), [], {})
        monkeypatch.setattr(provenance, "_active", current)
        return current

    cold = attempt()
    rows = scope.run()
    assert not cold.cache_only and cold.hits == 0
    decisions = [item for item in cold.events if "budget" in item]
    assert sorted(item["budget"] for item in decisions) == [1, 3]
    assert all(item["refit"] and not item["held_out_test_used"] and not item["recovered"] for item in decisions)
    assert {e["experiment"] for e in cold.events if e["role"] == "tuning"} == {r["experiment_id"] for r in rows}
    assert [row["model"] for row in rows] == ["Random Forest", "Decision Tree"]
    folds = [line for line in scope.lines if "[FOLD]" in line]
    assert len(folds) == 40
    assert all(
        "Global:" in line and "Local:" in line and "Classifier ETA:" in line and "full (2)" in line for line in folds
    )
    assert any("Classifier: 2/2 - Decision Tree" in line for line in folds)
    assert len(scope.processes) == 2
    cache = scope.paths[0] / rows[0]["experiment_id"]
    manifest = scope.paths[1] / rows[0]["experiment_id"] / "manifest.json"
    assert json.loads(manifest.read_text())["winner"] == 0
    scope.execution.update(classifier_workers=1, classifier_threads=1)
    replay = attempt()
    assert scope.run() == rows
    assert replay.cache_only and replay.hits == 4
    replayed = [item for item in replay.events if "budget" in item]
    assert len(replayed) == 2 and all(not item["refit"] and item["recovered"] == item["budget"] for item in replayed)
    assert len(scope.processes) == 2
    with FileLock(cache / ".lock"), pytest.raises(Timeout):
        scope.run()
    scope.lines.clear()
    trial = cache / "000001.json"
    original = json.loads(trial.read_text())
    trial.unlink()
    mixed = attempt()
    assert scope.run()[0]["best_params"] == rows[0]["best_params"]
    assert not mixed.cache_only and mixed.hits == 3
    assert len(scope.processes) == 3
    assert sum("[FOLD]" in line for line in scope.lines) == 10
    assert json.loads(trial.read_text())["metrics"] == original["metrics"]
    assert len(pd.read_csv(scope.paths[2])) == 2


@pytest.mark.parametrize("interrupt", [True, False])
def test_worker_loss_preserves_durable_trials(scope, monkeypatch, interrupt):
    """A killed worker and an interrupted coordinator both leave a resumable prefix."""
    scope.execution["classifier_workers"] = 1
    grant = scheduler.StudyState.grant
    calls = 0

    def disrupt(self, slots):
        nonlocal calls
        calls += 1
        if calls == 2:
            if interrupt:
                raise KeyboardInterrupt
            self.process.kill()
        else:
            grant(self, slots)

    with monkeypatch.context() as context:
        context.setattr(scheduler.StudyState, "grant", disrupt)
        with pytest.raises(KeyboardInterrupt if interrupt else RuntimeError):
            scope.run()
    assert len(list(scope.paths[0].glob("*/*[0-9].json"))) == 1
    assert not scope.paths[2].exists()
    scope.execution.update(classifier_workers=-1, classifier_threads=-1)
    assert len(scope.run()) == 2
    assert sum("[FOLD]" in line for line in scope.lines) == 40


def test_readonly_mappings(scope, tmp_path):
    """Each study opens the same backing file with immutable labels, folds and predictors."""
    descriptor = tmp_path / "inputs"
    scheduler._stage(descriptor, scope.data, scope.rep)
    first, second = (joblib.load(descriptor, mmap_mode="r") for _ in range(2))
    for key in ("sample", "labels"):
        assert Path(first[key].filename).samefile(second[key].filename)
        assert not first[key].flags.writeable
    for expected, actual in zip(scope.data.folds, first["dataset"]["folds"], strict=True):
        for a, b in zip(expected, actual, strict=True):
            assert np.array_equal(a, b) and not b.flags.writeable


def test_paused_worker_still_costs_memory():
    """Returning compute does not release a live process's private pages."""
    requests = {name: Request(-1, 4, 100, 10) for name in "ABC"}
    budget = Limits(4, 3, 230)
    assert plan(requests, {"A": 2}, budget, resident={"A", "B"}).grants == {"B": 1}
    assert not plan(requests, {"A": 2}, Limits(4, 3, 220), resident={"A", "B"}).grants


def test_failed_fit_stops_dispatch(scope):
    """A rejected classifier parameter cannot publish a trial or launch a queued study."""
    scope.execution["classifier_workers"] = 1
    scope.plans["Random Forest"][0]["criterion"] = "invalid"
    with pytest.raises(RuntimeError, match="trial 1 failed"):
        scope.run()
    assert len(scope.processes) == 1 and not scope.paths[2].exists()
    assert not list(scope.paths[0].glob("*/*[0-9].json"))
    assert sum("[FAILED]" in line for line in scope.lines) == 1


def test_memory_refusal_before_staging(scope):
    """An impossible budget leaves no mappings, output files or live workers."""
    scope.execution["classifier_memory_budget_mb"] = 1
    with pytest.raises(RuntimeError, match="memory pressure"):
        scope.run()
    assert not scope.processes and not any(p.exists() for p in scope.paths)


def test_unverified_booster_refused_before_admission():
    """The default parallel linear updater can vary across schedules despite a fixed seed."""
    from xgboost import XGBClassifier

    with pytest.raises(ValueError, match="shotgun"):
        scheduler._request("XGBoost", XGBClassifier(random_state=42), [{"booster": "gblinear"}], {}, -1, 1, 128, 3)


def test_resident_credit_excludes_returned_slots(monkeypatch):
    """Retained scratch after a large fit must not fund another grant."""
    memory = SimpleNamespace(uss=160 * 1024**2)
    monkeypatch.setattr(scheduler.psutil, "Process", lambda pid: SimpleNamespace(memory_full_info=lambda: memory))
    paused = SimpleNamespace(process=SimpleNamespace(pid=1), slots=6)
    assert scheduler._resident({"A": paused}, {"A": Request(-1, 8, 100, 10)}) == 100


@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Requires POSIX process title inspection")
def test_classifier_titles(scope, monkeypatch):
    """Read each real worker and its reader while the worker waits for its first CPU grant."""
    seen: set[str] = set()
    grant = scheduler.StudyState.grant

    def inspect_grant(self, slots):
        name = self.options["model_name"]
        if name not in seen:
            pid = self.process.pid
            command = subprocess.check_output(["ps", "-ww", "-p", str(pid), "-o", "command="], text=True).strip()
            assert command == f"{prefix} [Classifier: {name}]"
            assert self.reader.name == f"{prefix} [Events: {name}]"
            if sys.platform == "linux":
                code = {"Random Forest": "RF", "Decision Tree": "DT"}[name]
                assert Path(f"/proc/{pid}/comm").read_text().strip() == f"DDOS-HPO-W-{code}"
                tid = self.reader.native_id
                assert Path(f"/proc/self/task/{tid}/comm").read_text().strip() == f"DDOS-HPO-E-{code}"
            seen.add(name)
        grant(self, slots)

    prefix = "DDoSDetector-Hyperparameters-LATAM [hyperparameters_optimization.py]"
    monkeypatch.setattr(scheduler.StudyState, "grant", inspect_grant)
    scope.run()
    assert seen == set(scope.plans)


def test_worker_accepts_prior_launcher(scope, monkeypatch):
    """A previously launched coordinator can finish queued work without display hints."""
    spawn = subprocess.Popen

    def previous_launcher(*args, **kwargs):
        if "utils.hpo_worker" in args[0]:
            kwargs["env"].pop("DDOS_HPO_CLASSIFIER")
            kwargs["env"].pop("DDOS_HPO_PROCESS_NAME")
        return spawn(*args, **kwargs)

    monkeypatch.setattr(scheduler.subprocess, "Popen", previous_launcher)
    assert len(scope.run()) == 2


def test_logistic_parallel_resume(scope, monkeypatch):
    """Interrupt after two parallel fits, resume serially and replay without rewriting any completed trial."""
    from sklearn.linear_model import LogisticRegression

    scope.models.clear()
    scope.plans.clear()
    name = "Logistic Regression"
    scope.models[name] = (LogisticRegression(random_state=42), {})
    scope.plans[name] = [{"C": value} for value in (0.1, 0.5, 1.0, 2.0)]
    scope.execution.update(trial_workers_by_model={"logistic_regression": 8}, n_jobs=2)
    grant = scheduler.StudyState.grant
    leases = []

    def interrupt(self, slots):
        """Stop at the second batch boundary when both previous results must be durable."""
        leases.append(slots)
        if len(leases) == 2:
            raise KeyboardInterrupt
        grant(self, slots)

    with monkeypatch.context() as context:
        context.setattr(scheduler.StudyState, "grant", interrupt)
        with pytest.raises(KeyboardInterrupt):
            scope.run()
    assert leases == [2, 2]
    assert any("trial workers=2, estimator jobs=1" in line for line in scope.lines)
    saved = {p: p.read_bytes() for p in scope.paths[0].glob("*/*[0-9].json")}
    assert len(saved) == 2
    del scope.execution["trial_workers_by_model"]
    rows = scope.run()
    assert all(p.read_bytes() == original for p, original in saved.items())
    assert sum("[FOLD]" in line for line in scope.lines) == 40
    scope.execution["trial_workers_by_model"] = {name: 3}
    assert scope.run() == rows
    assert len(scope.processes) == 2
    assert len(list(scope.paths[0].glob("*/*[0-9].json"))) == 4


def test_parallel_resume_serial_prefix(scope, monkeypatch):
    """Keep the serial forest checkpoint when the two remaining trials run concurrently."""
    scope.execution.update(classifier_workers=1, classifier_threads=-1)
    grant = scheduler.StudyState.grant

    def stop_after_first(self, slots):
        """Interrupt before a second serial fit can start."""
        if self.seen:
            raise KeyboardInterrupt
        grant(self, slots)

    with monkeypatch.context() as patch:
        patch.setattr(scheduler.StudyState, "grant", stop_after_first)
        with pytest.raises(KeyboardInterrupt):
            scope.run()
    (saved,) = scope.paths[0].glob("*/*[0-9].json")
    before = saved.read_bytes()
    scope.execution["trial_workers_by_model"] = {"rf": 2}
    scope.run()
    assert saved.read_bytes() == before
    assert sum("[FOLD]" in line for line in scope.lines) == 40
    assert any("trial workers=2, estimator jobs=1" in line for line in scope.lines)


def test_failed_batch_keeps_successful_sibling(scope):
    """Drain the successful sibling before reporting failure and leave the next batch untouched."""
    scope.execution.update(classifier_workers=1, classifier_threads=-1, trial_workers_by_model={"rf": 2})
    scope.plans["Random Forest"][0]["criterion"] = "invalid"
    with pytest.raises(RuntimeError, match="trial 1 failed"):
        scope.run()
    (saved,) = scope.paths[0].glob("*/*[0-9].json")
    assert json.loads(saved.read_text())["index"] == 1
    persisted = next(i for i, line in enumerate(scope.lines) if "[PERSISTED]" in line)
    failed = next(i for i, line in enumerate(scope.lines) if "[FAILED]" in line)
    assert persisted < failed
    assert len(scope.processes) == 1 and not scope.paths[2].exists()


def test_trial_memory_scales_with_slots():
    """Reserve another full fit per slot and reduce dynamic parallelism under a memory ceiling."""
    model = DecisionTreeClassifier(random_state=42)
    name = "Decision Tree"
    settings = {"classifier_threads_by_model": {}, "classifier_threads": None, "trial_workers_by_model": {name: 4}}
    request = scheduler._request(name, model, [{}] * 4, settings, -1, 12, 200, 3)
    assert request.memory(2) - request.memory(1) >= 384 + 10 * 12
    assert plan({name: request}, {}, Limits(4, 1, request.memory(2))).grants == {name: 2}
