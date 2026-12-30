"""Inspect the live OS view of Stacking's scoped process and thread names."""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from utils.stacking import process_titles as titles
from utils.stacking.run_context import current, grid_scope, scope
from utils.stacking.run_scheduler import RunBudget, RunTask, execute_runs, report_phase

BASE = "DDoSDetector-StackingFull-CIC0112-Runs12-AugOnly-NoModelRecovery"
pytestmark = pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="POSIX Stacking OS titles")


def _inspect(pid: int, full: str, short: str) -> None:
    """Read from another process, including procfs fields that differ from argv on Linux."""
    command = subprocess.check_output(["ps", "-ww", "-p", str(pid), "-o", "command="], text=True).strip()
    assert command == full
    if sys.platform == "linux":
        proc = Path("/proc") / str(pid)
        assert (proc / "cmdline").read_bytes().split(b"\x00")[0].decode() == full
        assert (proc / "comm").read_text().strip() == short
    elif pid == os.getpid():
        assert titles._thread_name() == short.encode()


def _hold(task: RunTask) -> None:
    """Keep a named Python callback alive until both evaluator threads are inspected."""
    writer, release = task.payload
    ready = threading.Event()

    def progress():
        ctx = current()
        writer.send((threading.get_native_id(), threading.current_thread().name, titles._thread_name(), ctx))
        ready.set()
        release.wait(20)

    thread = threading.Thread(target=titles.thread_target(progress, "Progress"))
    thread.start()
    try:
        assert ready.wait(10)
        report_phase("thread_ready")
    finally:
        thread.join(25)
        writer.close()


@pytest.mark.parametrize("ids", [(1, 2), (2, 6)])
def test_spawned_evaluators_and_owned_threads_are_distinct_while_overlapping(ids, tmp_path):
    """Use the real scheduler and synchronize inspection without races against worker exit."""
    context = mp.get_context("spawn")
    pipes = {run: context.Pipe(duplex=False) for run in ids}
    release = context.Event()
    seen = {}

    def event(row):
        if row["state"] != "thread_ready":
            return
        run = row["run_id"]
        reader = pipes[run][0]
        assert reader.poll(5)
        seen[run] = (row["pid"], *reader.recv())
        if len(seen) != len(ids):
            return
        try:
            assert len({pid for pid, *_ in seen.values()}) == len(ids)
            _inspect(os.getpid(), BASE + " [Coordinator]", "DDOS-COORD")
            for selected in ids:
                pid, tid, python_name, os_name, ctx = seen[selected]
                assert ctx.run_id == selected
                assert python_name == f"DDOS-R{selected}-PROG"
                assert os_name == python_name.encode()
                _inspect(pid, f"{BASE} [Run {selected}] [Evaluator]", f"DDOS-R{selected}-EVAL")
                if sys.platform == "linux":
                    assert Path(f"/proc/{pid}/task/{tid}/comm").read_text().strip() == python_name
        finally:
            release.set()

    try:
        with titles.process_title(BASE, "Coordinator"):
            execute_runs(
                [RunTask(run, (pipes[run][1], release), 1) for run in ids],
                _hold,
                config={},
                refresh=lambda task: task,
                scratch_dir=tmp_path,
                budget=RunBudget(2, 2, 2),
                on_event=event,
            )
        assert set(seen) == set(ids)
    finally:
        release.set()
        for pair in pipes.values():
            for channel in pair:
                channel.close()


def test_same_pid_inline_retry_cancellation_and_legacy_restore(tmp_path):
    """Inline and legacy paths must restore the same coordinator even on interruption."""
    owner = os.getpid()

    def evaluate(task):
        assert os.getpid() == owner
        _inspect(owner, f"{BASE} [Run {task.run_id}] [Inline]", f"DDOS-R{task.run_id}-INLINE")
        if task.payload:
            raise KeyboardInterrupt

    def schedule(tasks):
        execute_runs(
            tasks,
            evaluate,
            config={},
            refresh=lambda t: t,
            scratch_dir=tmp_path,
            budget=RunBudget(1, 1, 1),
            on_event=lambda row: None,
        )

    with titles.process_title(BASE, "Coordinator"):
        with pytest.raises(KeyboardInterrupt):
            schedule([RunTask(6, True, 1)])
        _inspect(owner, BASE + " [Coordinator]", "DDOS-COORD")
        schedule([RunTask(6, False, 1), RunTask(2, False, 1)])
        _inspect(owner, BASE + " [Coordinator]", "DDOS-COORD")
        config = {"stacking": {"experiment_run": 6}}
        with grid_scope(config, True, "file", "separate_files"):
            _inspect(owner, BASE + " [Coordinator]", "DDOS-COORD")
        with grid_scope(config, False, "file", "separate_files"):
            _inspect(owner, BASE + " [Run 6] [Inline]", "DDOS-R6-INLINE")
        _inspect(owner, BASE + " [Coordinator]", "DDOS-COORD")


def test_foreground_supervisor_feature_and_scoped_callback_restoration():
    """Protect immutable replay evidence and keep delayed callbacks independent of the current run."""
    pid = os.getpid()
    before = list(sys.argv), list(sys.orig_argv)
    snapshots = []
    restored = []

    def observe():
        snapshots.append((titles._thread_name(), current()))

    with titles.supervisor_title("stacking", "Boot Supervisor", {}, BASE):
        _inspect(pid, BASE + " [Boot Supervisor]", "DDOS-BOOT")
        assert before == (sys.argv, sys.orig_argv)
    with titles.process_title(BASE, "Feature", 6, feature="GA Features", worker=1), scope(run_id=6):
        _inspect(pid, BASE + " [Run 6] [Feature GA] [Worker 1]", "DDOS-R6-GA1")
        delayed = titles.thread_target(observe, "RAM")
        listener = titles.thread_target(observe, "Telegram", shared=True)

    def run_both():
        initial = (threading.current_thread().name, titles._thread_name())
        delayed()
        listener()
        restored.append((initial, (threading.current_thread().name, titles._thread_name())))

    with titles.process_title(BASE, "Inline", 2), scope(run_id=2):
        thread = threading.Thread(target=run_both)
        thread.start()
        thread.join(5)
        _inspect(pid, BASE + " [Run 2] [Inline]", "DDOS-R2-INLINE")
    assert snapshots[0][0] == b"DDOS-R6-RAM"
    callback = snapshots[0][1]
    assert callback is not None and callback.run_id == 6
    assert snapshots[1] == (b"DDOS-TG", None)
    assert restored[0][0] == restored[0][1]
    assert titles.base_title() is None


def test_missing_optional_process_api_keeps_scopes_and_restores_short_name(monkeypatch):
    """A process-title API outage must not hide a classifier error or change scientific state."""
    initial = titles._thread_name()
    monkeypatch.setitem(sys.modules, "setproctitle", None)
    with pytest.raises(ValueError, match="original"):
        with titles.process_title(BASE, "Evaluator", 2):
            assert titles.base_title() == BASE
            assert titles._thread_name() == b"DDOS-R2-EVAL"
            raise ValueError("original")
    assert titles.base_title() is None
    assert titles._thread_name() == initial


def _nested_feature(writer, release):
    """Enter the persistent worker's real task loop with a bounded stand-in for a model."""
    import gc
    import queue
    from types import SimpleNamespace

    from utils.stacking.worker_lifecycle import run_feature_set_process_worker

    feature = "GA Features"
    config = {"stacking": {"experiment_run": 6}, "runtime": {"execution_id": "OS-PROBE"}}
    payload = {
        "config": config,
        "runtime_process_name": BASE,
        "coordinator_pid": os.getppid(),
        "feature_set": feature,
        "worker_index": 1,
        "tasks": [{"experiment_run": 6}],
        "feature_metadata": {"feature_count": 3},
        "expected_train_count": 12,
        "optimized_params": {},
        "cache_ref_file": "fixture",
    }

    def inspect(*args):
        writer.send((current(), titles._thread_name()))
        assert release.wait(15)

    def ignore(*args, **kwargs):
        return None

    runtime = SimpleNamespace(
        acquire_model_retention_session_lock=ignore,
        configure_feature_process_parent_death=ignore,
        initialize_feature_process_logger=ignore,
        models_for_feature=ignore,
        build_feature_process_model_maps=ignore,
        read_feature_process_status=lambda state: {"features": {feature: {"cached": 0}}},
        load_cache_results=ignore,
        process_feature_process_task=inspect,
        logger=None,
        os=os,
        sys=sys,
        gc=gc,
        cleanup_feature_process_original_resources=ignore,
        cleanup_feature_process_ratio_data=ignore,
        cleanup_tracked_feature_source_directories=ignore,
    )
    statuses: queue.Queue = queue.Queue()
    run_feature_set_process_worker(payload, statuses, {}, _runtime=runtime)
    assert [statuses.get_nowait()["status"] for _ in range(2)] == ["started", "done"]
    assert current() is None and titles.base_title() is None
    writer.close()


def test_real_feature_worker_title_and_task_context():
    """Inspect a spawned feature worker while it owns its run-local queue."""
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    release = context.Event()
    child = context.Process(target=_nested_feature, args=(writer, release))
    child.start()
    writer.close()
    try:
        assert reader.poll(12)
        ctx, comm = reader.recv()
        assert (ctx.execution_id, ctx.run_id, ctx.role, ctx.phase) == ("OS-PROBE", 6, "Feature", "evaluation")
        assert comm == b"DDOS-R6-GA1"
        assert child.pid is not None
        _inspect(child.pid, BASE + " [Run 6] [Feature GA] [Worker 1]", "DDOS-R6-GA1")
    finally:
        release.set()
        reader.close()
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join(3)
        status = child.exitcode
        child.close()
    assert status == 0


def test_forest_prediction_tasks_only_rename_owned_threads_in_stacking(monkeypatch):
    """Check exact estimator probabilities and the OS name inside the actual block worker."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from classifiers import _random_forest_prediction as forest

    x = np.random.default_rng(6).normal(size=(90, 5))
    model = RandomForestClassifier(n_estimators=3, random_state=6, n_jobs=1).fit(x, np.arange(90) % 3)
    predict = model.predict_proba
    expected = predict(x)
    observations = []

    def inspect(block):
        observations.append((titles._thread_name(), current()))
        return predict(block)

    monkeypatch.setattr(forest, "_BLOCK_ROWS", 30)
    monkeypatch.setattr(model, "predict_proba", inspect)
    with titles.process_title(BASE, "Inline", 6), scope(run_id=6) as bound:
        result = forest._predict_rows(model, x, "predict_proba", None, 2)
        assert observations == [(b"DDOS-R6-RF", bound)] * 3
        np.testing.assert_array_equal(result, expected)
    observations.clear()
    outside = forest._predict_rows(model, x, "predict_proba", None, 2)
    assert all(ctx is None and name != b"DDOS-R6-RF" for name, ctx in observations)
    np.testing.assert_array_equal(outside, expected)


def test_cli_only_tolerates_missing_extension(monkeypatch, capsys):
    """Continue with the short title on ImportError and surface other failures."""
    import stacking

    def missing(*args, **kwargs):
        raise RuntimeError("unavailable") from ImportError("setproctitle")

    monkeypatch.setattr(stacking, "set_runtime_process_name", missing)
    stacking._initial_title(BASE, "stacking.py")
    stacking._initial_title(BASE, "stacking.py", {})
    assert capsys.readouterr().err.count("Full process title unavailable") == 1

    def broken(*args, **kwargs):
        raise RuntimeError("invalid title")

    monkeypatch.setattr(stacking, "set_runtime_process_name", broken)
    with pytest.raises(RuntimeError, match="invalid title"):
        stacking._initial_title(BASE, "stacking.py")


def test_hpo_roles_and_classifier_names():
    """Keep the custom prefix, distinct kernel names and original invocation across roles."""
    from classifiers.catalog import MODULES
    from utils import hpo_titles

    requested = "DDoSDetector-Hyperparameters-LATAM"
    prefix = requested + " [hyperparameters_optimization.py]"
    config = {"hyperparameters_optimization": {"process_name": "Configured"}}
    assert hpo_titles.prefix(None) == "DDoSDetector-hyperparameters_optimization.py"
    assert hpo_titles.prefix(prefix) == prefix
    pid = os.getpid()
    before = list(sys.argv), list(sys.orig_argv), titles._thread_name()
    with titles.supervisor_title("hyperparameters_optimization", "Boot Supervisor", config, requested):
        _inspect(pid, prefix + " [Boot Supervisor]", "DDOS-HPO-BOOT")
    with titles.supervisor_title("hyperparameters_optimization", "OOM Supervisor", config, None):
        _inspect(pid, "Configured [DDoSDetector] [hyperparameters_optimization.py] [OOM Supervisor]", "DDOS-HPO-OOM")
    names = set()
    with hpo_titles.process(requested, "Coordinator"):
        for model in MODULES:
            with hpo_titles.process(requested, "Classifier", model):
                name = titles._thread_name()
                assert name and name.startswith(b"DDOS-HPO-W-") and len(name) <= 15
                assert not name.endswith(b"UNKN")
                names.add(name)
        _inspect(pid, prefix + " [Coordinator]", "DDOS-HPO-COORD")
    assert len(names) == len(MODULES)
    assert before == (sys.argv, sys.orig_argv, titles._thread_name())


def test_hpo_trial_thread_restores_name_on_exception():
    """A reused executor thread must never keep the previous classifier's label."""
    from concurrent.futures import ThreadPoolExecutor
    from utils import hpo_titles

    def snapshot():
        return threading.current_thread().name, titles._thread_name()

    def fail():
        with hpo_titles.thread(None, "Trial", "LightGBM"):
            assert snapshot() == (
                "DDoSDetector-hyperparameters_optimization.py [Trial: LightGBM]",
                b"DDOS-HPO-T-LGBM",
            )
            raise RuntimeError("fixture")

    with ThreadPoolExecutor(max_workers=1) as pool:
        original = pool.submit(snapshot).result()
        with pytest.raises(RuntimeError, match="fixture"):
            pool.submit(fail).result()
        assert pool.submit(snapshot).result() == original
