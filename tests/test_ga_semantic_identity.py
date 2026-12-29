"""Versioned GA identity and raw-source recovery contracts."""

from typing import Any, Callable, cast

import ast
import hashlib
import io
import json
from pathlib import Path
import pickle
import random
import select
import signal
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import Mock, patch

from filelock import FileLock
import numpy as np
import pytest

from utils import ga_execution, selection_evidence
from utils.ga_execution import (
    GA_SOURCE_NAMES,
    RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS,
    RAW_V3_SEMANTIC_DIGESTS,
    FitnessStore,
    atomic_pickle,
    evaluate_batch,
    legacy_raw_v3_sources,
    migrate_v2_recovery,
    run_state_id,
    semantic_sources,
)


@pytest.mark.skipif(sys.platform == "win32", reason="requires a POSIX file lock and process signal")
@pytest.mark.parametrize("stop", ["orderly", "killed"])
def test_sweep_admission_refuses_live_owner_before_start_and_reuses_lock_path(tmp_path, stop):
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path / "results")
    state = tmp_path / "results" / config["genetic_algorithm"]["progress"]["state_dir_name"]
    state.mkdir(parents=True)
    lock_path = state / "ga-sweep.lock"
    source = (
        "from filelock import FileLock\n"
        "import sys\n"
        "with FileLock(sys.argv[1], timeout=0):\n"
        "    print('READY', flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", source, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdin, stdout, stderr = holder.stdin, holder.stdout, holder.stderr
    assert stdin is not None and stdout is not None and stderr is not None
    try:
        assert select.select([stdout], [], [], 10)[0], stderr.read() if holder.poll() is not None else ""
        assert stdout.readline().strip() == "READY"
        inode = lock_path.stat().st_ino
        with ExitStack() as stack:
            stack.enter_context(patch.object(ga, "CONFIG", config))
            stack.enter_context(
                patch.object(ga, "initialize_run_ga_config", return_value=str(tmp_path / "dataset.csv"))
            )
            stack.enter_context(
                patch.object(ga, "extract_ga_run_parameters", return_value=(2, 2, 2, 0.5, 0.01, 1, False, "dataset"))
            )
            start = stack.enter_context(patch.object(ga, "log_ga_run_start"))
            with pytest.raises(ga.SweepLockBusy, match="already owned or draining"):
                ga.run_genetic_algorithm(config=config, csv_path=str(tmp_path / "dataset.csv"))
            start.assert_not_called()
            sweep_start = stack.enter_context(patch.object(ga, "log_sweep_start"))
            with pytest.raises(ga.SweepLockBusy, match="already owned or draining"):
                ga.run_population_sweep("dataset", str(tmp_path / "dataset.csv"))
            sweep_start.assert_not_called()
            assert lock_path.stat().st_ino == inode
            independent = config["genetic_algorithm"]["export"]["results_dir"]
            config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path / "other-results")
            other_lock = ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))
            other_lock.release()
            config["genetic_algorithm"]["export"]["results_dir"] = independent
        if stop == "orderly":
            stdin.write("stop\n")
            stdin.flush()
            assert holder.wait(timeout=10) == 0
        else:
            holder.kill()
            assert holder.wait(timeout=10) == -signal.SIGKILL
        with patch.object(ga, "CONFIG", config):
            lock = ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))
            try:
                assert lock_path.stat().st_ino == inode
            finally:
                lock.release()
    finally:
        if holder.poll() is None:
            holder.send_signal(signal.SIGKILL)
            holder.wait(timeout=10)
        stdin.close()
        stdout.close()
        stderr.close()


@pytest.mark.skipif(sys.platform == "win32", reason="patches the POSIX lock backend")
def test_sweep_admission_reports_lock_backend_failure(tmp_path):
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path)
    with (
        patch.object(ga, "CONFIG", config),
        patch("filelock.UnixFileLock._acquire", side_effect=OSError("lock unavailable")),
    ):
        with pytest.raises(ga.SweepLockUnavailable, match="cannot safely acquire output lock"):
            ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))


@pytest.mark.skipif(sys.platform == "win32", reason="requires a POSIX lock backend")
def test_sweep_rejects_soft_lock_backend(tmp_path):
    import filelock
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path)
    with patch.object(ga, "CONFIG", config), patch.object(filelock, "FileLock", filelock.SoftFileLock):
        with pytest.raises(ga.SweepLockUnavailable, match="kernel-backed"):
            ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))


@pytest.mark.skipif(sys.platform == "win32", reason="requires a POSIX file lock and process signal")
@pytest.mark.parametrize("held_lock", ["ga_progress", "custom_progress"])
def test_custom_state_directory_obeys_fixed_and_configured_lock(tmp_path, held_lock):
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path / "results")
    config["genetic_algorithm"]["progress"]["state_dir_name"] = "custom_progress"
    lock_path = tmp_path / "results" / held_lock / "ga-sweep.lock"
    lock_path.parent.mkdir(parents=True)
    with FileLock(str(lock_path), timeout=0), patch.object(ga, "CONFIG", config):
        with pytest.raises(ga.SweepLockBusy):
            ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))
    with patch.object(ga, "CONFIG", config):
        lock = ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))
        assert len(lock.paths) == 2
        lock.release()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink behavior")
def test_sweep_deduplicates_symlinked_lock_paths(tmp_path):
    import genetic_algorithm as ga

    output_dir = tmp_path / "results"
    state_dir = output_dir / "custom_progress"
    state_dir.mkdir(parents=True)
    (output_dir / "ga_progress").symlink_to(state_dir, target_is_directory=True)
    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(output_dir)
    config["genetic_algorithm"]["progress"]["state_dir_name"] = "custom_progress"
    with patch.object(ga, "CONFIG", config):
        lock = ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))
        try:
            assert len(lock.paths) == 1
        finally:
            lock.release()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink behavior")
def test_sweep_reports_symlink_loop_as_unavailable(tmp_path):
    import genetic_algorithm as ga

    output_dir = tmp_path / "results"
    output_dir.mkdir()
    (output_dir / "ga_progress").symlink_to("ga_progress", target_is_directory=True)
    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(output_dir)
    with patch.object(ga, "CONFIG", config):
        with pytest.raises(ga.SweepLockUnavailable, match="cannot resolve output lock"):
            ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))


def test_skip_train_refuses_busy_output_before_start(tmp_path):
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path)
    lock_path = tmp_path / "ga_progress" / "ga-sweep.lock"
    lock_path.parent.mkdir(parents=True)
    with (
        FileLock(str(lock_path), timeout=0),
        patch.object(ga, "CONFIG", config),
        patch.object(ga, "initialize_run_ga_config", return_value=str(tmp_path / "dataset.csv")),
        patch.object(ga, "extract_ga_run_parameters", return_value=(2, 2, 2, 0.5, 0.01, 1, True, "dataset")),
        patch.object(ga, "log_ga_run_start") as start,
        patch.object(ga, "handle_skip_train_if_model_exists") as skip,
    ):
        with pytest.raises(ga.SweepLockBusy):
            ga.run_genetic_algorithm(config=config, csv_path=str(tmp_path / "dataset.csv"))
        start.assert_not_called()
        skip.assert_not_called()


def test_sweep_rejects_foreign_lock_token(tmp_path):
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path)
    with patch.object(ga, "CONFIG", config), patch.object(ga, "log_sweep_start") as start:
        with pytest.raises(ValueError, match="different GA output scope"):
            ga.run_population_sweep("dataset", str(tmp_path / "dataset.csv"), sweep_lock=object())
        start.assert_not_called()
        released = ga.acquire_sweep_lock(str(tmp_path / "dataset.csv"))
        released.release()
        with pytest.raises(ValueError, match="different GA output scope"):
            ga.run_population_sweep("dataset", str(tmp_path / "dataset.csv"), sweep_lock=released)
        start.assert_not_called()


def test_semantic_identity_and_verified_legacy_archive():
    originals = legacy_raw_v3_sources()
    assert semantic_sources(originals) == RAW_V3_SEMANTIC_DIGESTS
    current = tuple(Path(name).read_text(encoding="utf-8") for name in GA_SOURCE_NAMES)
    current_identity = semantic_sources(current)
    assert current_identity != RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS
    assert current_identity[2:] == RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS[2:]
    changed_current = list(current)
    changed_current[0] = changed_current[0].replace("result /= len(trees)", "result /= (len(trees) + 1)")
    if changed_current[0] == current[0]:
        changed_current[0] = current[0].replace("configured == 0", "configured == 1", 1)
    assert semantic_sources(changed_current) != current_identity
    changed = list(originals)
    changed[2] = "# ordinary comment\n" + changed[2].replace("import json", "import json  # more commentary", 1)
    assert semantic_sources(changed) == RAW_V3_SEMANTIC_DIGESTS
    changed[2] = ast.unparse(ast.parse(originals[2]))
    assert semantic_sources(changed) == RAW_V3_SEMANTIC_DIGESTS
    changed[2] = changed[2].replace("result /= len(trees)", "result /= (len(trees) + 1)")
    assert semantic_sources(changed) != RAW_V3_SEMANTIC_DIGESTS
    with patch(
        "utils.ga_execution.gzip.open",
        return_value=io.StringIO(json.dumps({**dict(zip(GA_SOURCE_NAMES, originals)), GA_SOURCE_NAMES[0]: "unknown"})),
    ):
        with pytest.raises(RuntimeError, match="legacy source digest"):
            legacy_raw_v3_sources()


def test_ga_oom_supervision_requires_resumable_execution(tmp_path, monkeypatch):
    source = Path("genetic_algorithm.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    predicate = next(
        node
        for branch in module.body
        if isinstance(branch, ast.If)
        for node in branch.body
        if isinstance(node, ast.FunctionDef) and node.name == "_ga_oom_recovery_allowed"
    )
    scope: dict[str, object] = {}
    exec(compile(ast.Module(body=[predicate], type_ignores=[]), "genetic_algorithm.py", "exec"), scope)
    allowed = cast(Callable[[dict, list[str]], bool], scope["_ga_oom_recovery_allowed"])
    assert allowed({}, [])
    assert allowed({"execution": {"resume_progress": True}}, [])
    assert not allowed({"execution": {"resume_progress": False}}, [])
    assert not allowed({"execution": {"resume_progress": True}}, ["--no-resume"])
    assert not allowed({"execution": {"resume_progress": True}}, ["--no-res"])

    bootstrap = next(branch for branch in module.body if isinstance(branch, ast.If) and predicate in branch.body)
    script_path = Path("genetic_algorithm.py").resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script_path)])
    (tmp_path / "config.yml").write_text("execution:\n  resume_progress: false\n", encoding="utf-8")
    with patch("utils.oom_supervisor.capture_execution_context", side_effect=AssertionError("supervised")):
        exec(
            compile(ast.Module(body=[bootstrap], type_ignores=[]), str(script_path), "exec"),
            {
                "__name__": "__main__",
                "__file__": str(script_path),
            },
        )


def test_raw_migration_recovers_rows_states_and_survives_interruption(tmp_path):
    state = tmp_path / "ga_progress"
    state.mkdir()
    csv_path = tmp_path / "dataset.csv"
    csv_path.write_text("a,label\n1,0\n", encoding="utf-8")
    old_fitness, new_fitness = "old-fitness", "new-fitness"
    old_run, new_run = "old-run", "new-run"
    args = (csv_path, 2, 4, 0.5, 0.01, 1, 2)
    old_id, new_id = run_state_id(old_run, *args), run_state_id(new_run, *args)
    old_db = state / f"fitness-{old_fitness}.sqlite3"
    metrics = (0.9, 0.9, 0.9, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    store = FitnessStore(old_db)
    store.put((1, 0), metrics)
    store.close()
    rng = random.Random(73).getstate()
    numpy_rng = np.random.RandomState(73).get_state()
    assert isinstance(numpy_rng, tuple)
    history = {key: [0.7, 0.75] for key in ga_execution.HISTORY_KEYS}
    history["best_f1"][0] = np.nan
    generation = {
        "gen": 2,
        "population": [([1, 0], (0.75, -1)), ([0, 1], (0.7, -1))],
        "hof": ([1, 0], (0.75, -1)),
        "random_state": rng,
        "numpy_state": numpy_rng,
        "history": history,
    }
    complete: dict[Any, Any] = {
        "gens_ran": 4,
        "best_ind": [1, 0],
        "metrics": metrics,
        "best_features": ["a"],
        "history_data": {key: [0.7] * 4 for key in ga_execution.HISTORY_KEYS},
        "random_state": rng,
        "numpy_state": numpy_rng,
    }
    complete["history_data"]["best_f1"][0] = np.nan
    for suffix, payload in (("_gen.pkl", generation), ("_run.pkl", complete)):
        atomic_pickle(state / (old_id + suffix), payload)
    originals = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in state.iterdir()}
    params = (tmp_path, state, old_fitness, new_fitness, old_run, new_run, csv_path, 2, 2, 4, 0.5, 0.01, 1, 2, 2)
    publish = ga_execution._publish_copy
    calls = 0

    def interrupted(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("simulated interruption")
        return publish(source, destination)

    with patch.object(ga_execution, "_publish_copy", side_effect=interrupted):
        with pytest.raises(KeyboardInterrupt, match="simulated interruption"):
            migrate_v2_recovery(*params, migration_kind="raw-v3")
    assert not (state / f"migration-{new_run}.pkl").exists()

    def migrate():
        with FileLock(str(state / "ga-sweep.lock"), timeout=10):
            migrate_v2_recovery(*params, migration_kind="raw-v3")

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda _: migrate(), range(2)))
    for suffix in ("_gen.pkl", "_run.pkl"):
        assert (state / (new_id + suffix)).read_bytes() == (state / (old_id + suffix)).read_bytes()
    assert pickle.loads((state / (new_id + "_gen.pkl")).read_bytes())["random_state"] == rng
    np.testing.assert_array_equal(
        pickle.loads((state / (new_id + "_gen.pkl")).read_bytes())["numpy_state"][1], numpy_rng[1]
    )
    assert pickle.loads((state / (new_id + "_run.pkl")).read_bytes())["metrics"] == metrics
    new_store = FitnessStore(state / f"fitness-{new_fitness}.sqlite3")
    try:
        assert new_store.get((1, 0)) == metrics
        assert evaluate_batch(
            [(1, 0)],
            lambda _: pytest.fail("fitness recomputed"),
            new_store.get,
            lambda *_: pytest.fail("fitness overwritten"),
            lambda *_: None,
        ) == [(0.75, -1)]
    finally:
        new_store.close()
    for name, digest in originals.items():
        assert hashlib.sha256((state / name).read_bytes()).hexdigest() == digest
    migrate()
    with pytest.raises(RuntimeError, match="Invalid hybrid"):
        ga_execution.validate_hybrid_checkpoint(state / (new_id + "_gen.pkl"), 2, 4, 2)
    assert ga_execution.validate_hybrid_checkpoint(state / (new_id + "_gen.pkl"), 2, 4, 2, allow_nan_history=True) == 2
    assert ga_execution.validate_hybrid_checkpoint(state / (new_id + "_run.pkl"), 2, 4, 2, allow_nan_history=True) == 4
    with pytest.raises(RuntimeError, match="No matching raw-v3 generation/run checkpoints"):
        migrate_v2_recovery(
            tmp_path,
            state,
            "unknown",
            "unapproved",
            "unknown-run",
            "unapproved-run",
            csv_path,
            2,
            2,
            4,
            0.5,
            0.01,
            1,
            2,
            2,
            migration_kind="raw-v3",
        )
    assert not (state / "fitness-unapproved.sqlite3").exists()


def test_raw_checkpoint_only_and_empty_hof_are_preserved(tmp_path):
    state = tmp_path / "ga_progress"
    state.mkdir()
    csv_path = tmp_path / "data.csv"
    old_id = run_state_id("old-run", csv_path, 2, 4, 0.5, 0.01, 1, 2)
    new_id = run_state_id("new-run", csv_path, 2, 4, 0.5, 0.01, 1, 2)
    history = {key: [0.0, 0.0] for key in ga_execution.HISTORY_KEYS}
    history["best_f1"] = [np.nan, np.nan]
    payload = {
        "gen": 2,
        "population": [([1, 0], ()), ([0, 1], ())],
        "hof": None,
        "history": history,
        "random_state": random.Random(9).getstate(),
        "numpy_state": np.random.RandomState(9).get_state(),
    }
    source = state / (old_id + "_gen.pkl")
    atomic_pickle(source, payload)
    with pytest.raises(RuntimeError, match="Invalid hybrid"):
        ga_execution.validate_hybrid_checkpoint(source, 2, 4, 2)
    params = (tmp_path, state, "old-fit", "new-fit", "old-run", "new-run", csv_path, 2, 2, 4, 0.5, 0.01, 1, 2, 2)
    migrate_v2_recovery(*params, migration_kind="raw-v3")
    target = state / (new_id + "_gen.pkl")
    assert target.read_bytes() == source.read_bytes()
    assert (
        ga_execution.validate_hybrid_checkpoint(
            target, 2, 4, 2, allow_nan_history=True, allow_incomplete_population=True
        )
        == 2
    )
    assert not (state / "fitness-new-fit.sqlite3").exists()
    migrate_v2_recovery(*params, migration_kind="raw-v3")


@pytest.mark.parametrize("candidate", [False, True])
def test_actual_legacy_software_and_sweep_identities(candidate, tmp_path):
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["genetic_algorithm"]["multiprocessing"]["performance_candidate"] = candidate
    with patch.object(ga, "CONFIG", config):
        source = legacy_raw_v3_sources()
        old_software = ga.ga_identity_for_sources(source)
        migration, recognized, kind = ga.ga_recovery_source()
        assert (migration, recognized, kind) == (None, None, None)
        csv_path = tmp_path / "dataset.csv"
        csv_path.write_text("feature,label\n1,0\n2,1\n", encoding="utf-8")
        data = (np.array([[1.0], [2.0]]), np.array([[3.0]]), np.array([0, 1]), np.array([1]), ["feature"])
        base = ga.identity(
            old_software,
            ga.file_digest(csv_path),
            ["feature"],
            ga.array_digest(data[0]),
            ga.array_digest(data[2]),
            config["genetic_algorithm"]["cross_validation"],
            config["genetic_algorithm"]["early_stop"]["acc_threshold"],
            config["genetic_algorithm"]["early_stop"]["folds"],
        )
        expected = ga.identity(base, "performance-candidate-v1") if candidate else base
        assert ga.ga_sweep_identity(data, csv_path)[0] != expected
        if candidate:
            assert (
                ga.identity(ga.ga_sweep_identity(data, csv_path, old_software)[0], "performance-candidate-v1")
                == expected
            )
        else:
            assert ga.ga_sweep_identity(data, csv_path, old_software)[0] == expected
        # Verify the low-level legacy migration within its own software generation.
        legacy_target = ga.ga_identity_for_sources(RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS)
        current_fitness, current_run_base = ga.ga_sweep_identity(data, csv_path, legacy_target)
        assert current_fitness != ga.ga_sweep_identity(data, csv_path)[0]
        old_run_base = ga.identity(
            expected,
            ga.array_digest(data[1]),
            ga.array_digest(data[3]),
            config["genetic_algorithm"]["early_stop"]["generations"],
        )
        old_run = ga.identity(old_run_base, 2, 2, 4, 0.5, 0.01)
        new_run = ga.identity(current_run_base, 2, 2, 4, 0.5, 0.01)
        state = tmp_path / "ga_progress"
        state.mkdir()
        mask = (1,)
        fitness = (0.9, 0.9, 0.9, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        store = FitnessStore(state / f"fitness-{expected}.sqlite3")
        store.put(mask, fitness)
        store.close()
        folds = config["genetic_algorithm"]["cross_validation"]["n_folds"]
        old_state_id = run_state_id(old_run, csv_path, 2, 4, 0.5, 0.01, 1, folds)
        new_state_id = run_state_id(new_run, csv_path, 2, 4, 0.5, 0.01, 1, folds)
        complete = {
            "gens_ran": 4,
            "best_ind": [1],
            "metrics": fitness,
            "best_features": ["feature"],
            "history_data": {key: [0.75] * 4 for key in ga_execution.HISTORY_KEYS},
            "random_state": random.Random(7).getstate(),
            "numpy_state": np.random.RandomState(7).get_state(),
        }
        atomic_pickle(state / (old_state_id + "_run.pkl"), complete)
        migrate_v2_recovery(
            tmp_path,
            state,
            expected,
            current_fitness,
            old_run,
            new_run,
            csv_path,
            2,
            2,
            4,
            0.5,
            0.01,
            1,
            folds,
            1,
            migration_kind="raw-v3",
        )
        assert (state / (new_state_id + "_run.pkl")).read_bytes() == (state / (old_state_id + "_run.pkl")).read_bytes()
        store = FitnessStore(state / f"fitness-{current_fitness}.sqlite3")
        try:
            assert store.get(mask) == fitness
        finally:
            store.close()


def test_raw_sqlite_wal_pages_survive_snapshot_and_checkpoint(tmp_path):
    state = tmp_path / "ga_progress"
    state.mkdir()
    old_db = state / "fitness-old.sqlite3"
    connection = sqlite3.connect(old_db)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE fitness (mask TEXT PRIMARY KEY, metrics TEXT NOT NULL)")
        metrics = [0.9, 0.9, 0.9, 0.75, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        connection.execute("INSERT INTO fitness VALUES (?, ?)", ("10", json.dumps(metrics)))
        connection.commit()
        assert (state / "fitness-old.sqlite3-wal").exists()
        params = (
            tmp_path,
            state,
            "old",
            "new",
            "old-run",
            "new-run",
            tmp_path / "data.csv",
            2,
            2,
            4,
            0.5,
            0.01,
            1,
            2,
            2,
        )
        migrate_v2_recovery(*params, migration_kind="raw-v3")
    finally:
        connection.close()
    store = FitnessStore(state / "fitness-new.sqlite3")
    try:
        assert store.get((1, 0)) == tuple(metrics)
    finally:
        store.close()
    migrate_v2_recovery(*params, migration_kind="raw-v3")


def test_fitness_store_closes_failed_initialization():
    connection = Mock()
    connection.execute.side_effect = sqlite3.DatabaseError("injected")
    with patch("utils.ga_execution.sqlite3.connect", return_value=connection):
        with pytest.raises(sqlite3.DatabaseError, match="injected"):
            FitnessStore("unused")
    connection.close.assert_called_once()


@pytest.mark.parametrize("matching_cache", [False, True])
@pytest.mark.parametrize("resume,caching", [(True, True), (False, True), (True, False)])
def test_sweep_preserves_unrelated_identities_and_opens_only_matching_cache(
    tmp_path, capsys, matching_cache, resume, caching
):
    """Exercise real startup and cleanup without running an expensive population sweep."""
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["execution"]["resume_progress"] = resume
    config["genetic_algorithm"]["caching"]["enabled"] = caching
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path)
    csv_path = tmp_path / "dataset.csv"
    csv_path.write_text("feature,label\n1,0\n2,1\n", encoding="utf-8")
    data = (np.array([[1.0], [2.0]]), np.array([[3.0]]), np.array([0, 1]), np.array([1]), ["feature"])
    state = (
        selection_evidence.training_directory(tmp_path, csv_path)
        / config["genetic_algorithm"]["progress"]["state_dir_name"]
    )
    state.mkdir(parents=True)
    mask = (1,)
    metrics = (0.9, 0.9, 0.9, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    unrelated = state / "fitness-unrelated.sqlite3"
    store = FitnessStore(unrelated)
    store.put(mask, metrics)
    store.close()
    checkpoint = state / "unrelated_gen.pkl"
    checkpoint.write_bytes(b"unrelated checkpoint must not be loaded")
    originals = {path: path.read_bytes() for path in (unrelated, checkpoint)}

    with ExitStack() as stack:
        stack.enter_context(patch.object(ga, "CONFIG", config))
        stack.enter_context(patch.object(ga, "GA_STORE", None))
        stack.enter_context(patch.object(ga, "log_sweep_start", return_value=1))
        stack.enter_context(patch.object(ga, "prepare_sweep_data", return_value=data))
        stack.enter_context(patch.object(ga, "ga_recovery_source", return_value=(None, None, None)))
        stack.enter_context(patch.object(ga, "send_exception_via_telegram"))
        fitness_id, _ = ga.ga_sweep_identity(data, csv_path)
        current = state / f"fitness-{fitness_id}.sqlite3"
        if matching_cache:
            store = FitnessStore(current)
            store.put(mask, metrics)
            store.close()

        def reached_evaluation(*args):
            if resume and caching:
                assert ga.GA_STORE is not None
                assert ga.GA_STORE.get(mask) == (metrics if matching_cache else None)
                ga.GA_STORE.put(mask, metrics)
            else:
                assert ga.GA_STORE is None
            raise RuntimeError("test sweep boundary")

        stack.enter_context(patch.object(ga, "create_sweep_results_and_pool", side_effect=reached_evaluation))
        with pytest.raises(RuntimeError, match="test sweep boundary"):
            ga.run_population_sweep("dataset", str(csv_path), n_generations=2, min_pop=2, max_pop=2, runs=1)
        output = capsys.readouterr().out
        assert ("Starting a fresh fitness cache" in output) == (resume and caching and not matching_cache)
        if resume and caching and not matching_cache:
            assert str(current) in output
            assert "will not be reused without verified migration" in output
        assert ga.GA_STORE is ga.GA_FITNESS_ID is ga.GA_RUN_ID is None
        with FileLock(str(state / "ga-sweep.lock"), timeout=0):
            if resume and caching:
                store = FitnessStore(current)
                try:
                    assert store.get(mask) == metrics
                finally:
                    store.close()
            else:
                assert current.exists() == matching_cache
    for path, original in originals.items():
        assert path.read_bytes() == original


@pytest.mark.parametrize("candidate", [False, True])
def test_sweep_preserves_incompatible_verified_raw_cache(tmp_path, capsys, candidate):
    """Keep old checkpoints available without migrating their scores into fold-local evaluation."""
    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path)
    config["genetic_algorithm"]["multiprocessing"]["performance_candidate"] = candidate
    csv_path = tmp_path / "dataset.csv"
    csv_path.write_text("feature,label\n1,0\n2,1\n", encoding="utf-8")
    data = (np.array([[1.0], [2.0]]), np.array([[3.0]]), np.array([0, 1]), np.array([1]), ["feature"])
    state = tmp_path / config["genetic_algorithm"]["progress"]["state_dir_name"]
    state.mkdir()
    metrics = (0.9, 0.9, 0.9, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    with ExitStack() as stack:
        stack.enter_context(patch.object(ga, "CONFIG", config))
        stack.enter_context(patch.object(ga, "GA_STORE", None))
        stack.enter_context(patch.object(ga, "log_sweep_start", return_value=1))
        stack.enter_context(patch.object(ga, "prepare_sweep_data", return_value=data))
        stack.enter_context(patch.object(ga, "send_exception_via_telegram"))
        assert ga.ga_recovery_source() == (None, None, None)
        old_software = ga.ga_identity_for_sources(legacy_raw_v3_sources())
        old_fitness, _ = ga.ga_sweep_identity(data, csv_path, old_software)
        if candidate:
            old_fitness = ga.identity(old_fitness, "performance-candidate-v1")
        old_path = state / f"fitness-{old_fitness}.sqlite3"
        store = FitnessStore(old_path)
        store.put((1,), metrics)
        store.close()
        original = old_path.read_bytes()
        current_fitness, _ = ga.ga_sweep_identity(data, csv_path)
        assert current_fitness != old_fitness

        def reached_evaluation(*args):
            assert ga.GA_FITNESS_ID == current_fitness
            assert ga.GA_STORE is not None
            assert ga.GA_STORE.get((1,)) is None
            assert not (state / f"migration-{ga.GA_RUN_ID}.pkl").exists()
            raise RuntimeError("test sweep boundary")

        stack.enter_context(patch.object(ga, "create_sweep_results_and_pool", side_effect=reached_evaluation))
        with pytest.raises(RuntimeError, match="test sweep boundary"):
            ga.run_population_sweep("dataset", str(csv_path), n_generations=2, min_pop=2, max_pop=2, runs=1)
        assert ga.GA_STORE is ga.GA_FITNESS_ID is ga.GA_RUN_ID is None
        output = capsys.readouterr().out
        assert "Migrated" not in output
        assert "Starting a fresh fitness cache" not in output
        assert old_path.read_bytes() == original


@pytest.mark.parametrize("index", [0, 2])
def test_typing_compatibility_map_rejects_changed_computation(index):
    sources = [Path(name).read_text(encoding="utf-8") for name in GA_SOURCE_NAMES]
    current_identity = semantic_sources(sources)
    assert current_identity != RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS
    original = sources[index]
    sources[index] = (
        original.replace('parallel_backend)("threading")', 'parallel_backend)("loky")')
        if index == 0
        else original.replace("parallel_backend)('threading')", "parallel_backend)('loky')")
    )
    assert sources[index] != original
    assert semantic_sources(sources) != current_identity
