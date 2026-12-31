"""Pin recovery identities before editing source contracts or serialized names."""

import hashlib
import inspect
import io
import json
import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from utils import boot_backend, ga_execution, oom_artifact


def test_source_contracts_distinguish_raw_and_semantic_identity(tmp_path: Path) -> None:
    """Only the GA semantic identity tolerates unreviewed docstring edits."""
    original = (
        b'"""Prior module."""\n'
        b'class Model:\n    """Prior model."""\n    weight = 2\n'
        b'def run_population_sweep():\n    """Prior function."""\n    return Model.weight\n'
        b'async def evaluate():\n    """Prior coroutine."""\n    return 1\n'
    )
    documented = original.replace(b"Prior", b"Updated")
    changed = documented.replace(b"weight = 2", b"weight = 3")
    semantic = []
    raw = set()
    for source in (original, documented, changed):
        semantic.append(ga_execution.semantic_sources([source] * 3))
        script = tmp_path / "genetic_algorithm.py"
        script.write_bytes(source)
        digest = oom_artifact.scientific_source_sha256(script)
        assert digest == hashlib.sha256(source).hexdigest()
        raw.add(digest)
    assert len(raw) == 3
    assert semantic[0][0] == "ga-ast-v1"
    assert semantic[0] == semantic[1]
    assert all(before != after for before, after in zip(semantic[1][1:], semantic[2][1:], strict=True))


def test_legacy_archive_requires_original_bytes_even_for_inert_edits() -> None:
    """A semantic match cannot authorize a rewritten raw-v3 archive."""
    originals = ga_execution.legacy_raw_v3_sources()
    assert ga_execution.semantic_sources(originals) == ga_execution.RAW_V3_SEMANTIC_DIGESTS
    files = dict(zip(ga_execution.GA_SOURCE_NAMES, originals, strict=True))
    for name, source in files.items():
        for addition in ("\n# documentation\n", "\nweight = 3\n"):
            stream = io.StringIO(json.dumps({**files, name: source + addition}))
            with patch.object(ga_execution.gzip, "open", return_value=stream):
                with pytest.raises(RuntimeError, match="Invalid bundled GA legacy"):
                    ga_execution.legacy_raw_v3_sources()


@pytest.mark.skipif(os.name == "nt", reason="Bootstrap ownership requires POSIX file permissions")
def test_bootstrap_preserves_exact_source_and_checks_previous_copy(tmp_path: Path) -> None:
    """Allow recorded prior bytes and refuse unrecorded changes without installing anything."""
    runner = Mock(side_effect=AssertionError("unexpected service command"))
    backend = boot_backend.Backend(
        tmp_path / "repo",
        tmp_path / "state",
        "fixture",
        "host",
        home=tmp_path,
        config_home=tmp_path / "config",
        platform="linux",
        runner=runner,
    )
    source = inspect.getsource(boot_backend._bootstrap_main)
    original = backend.bootstrap_text()
    assert original.startswith("from __future__ import annotations\n\n" + source)
    assert original == backend.bootstrap_text()
    path = backend.bootstrap_path
    assert path.is_relative_to(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(original.encode())
    path.chmod(0o600)
    record = {"bootstrap_sha256": hashlib.sha256(original.encode()).hexdigest()}
    for edited in (source.replace('"""', '"""Updated ', 1), source + "    return 99\n"):
        assert source != edited
        with patch.object(boot_backend, "inspect") as reader:
            reader.getsource.return_value = edited
            assert backend.bootstrap_text() == original.replace(source, edited, 1)
            reader.getsource.assert_called_once_with(boot_backend._bootstrap_main)
            assert backend._owned_bootstrap(record)
            with pytest.raises(boot_backend.BackendError, match="dispatcher changed"):
                backend._owned_bootstrap({})
    runner.assert_not_called()


@pytest.mark.parametrize("bundle", [False, True], ids=["single", "bundle"])
def test_completion_record_round_trip_and_corruption(tmp_path: Path, bundle: bool) -> None:
    """Both completion schemas require the expected identity and every recorded byte."""
    output = tmp_path / "result"
    extra = tmp_path / "metrics"
    output.write_bytes(b"model")
    extra.write_bytes(b"0.83")
    record: dict[str, object] = {"schema_version": 2 if bundle else 1, "identity": "fixture"}
    if bundle:
        record["artifacts"] = {
            str(output.resolve()): hashlib.sha256(b"model").hexdigest(),
            str(extra.resolve()): hashlib.sha256(b"0.83").hexdigest(),
        }
        matches = oom_artifact.bundle_completed_matches
    else:
        record["sha256"] = hashlib.sha256(b"model").hexdigest()
        matches = oom_artifact.completed_matches

    sidecar = tmp_path / "result.oom-complete.json"
    assert not matches(output, "fixture")
    for invalid in ("{", json.dumps({**record, "schema_version": 3})):
        sidecar.write_text(invalid, encoding="utf-8")
        assert not matches(output, "fixture")
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    assert matches(output, "fixture")
    assert not matches(output, "changed")
    sidecar.unlink()
    with patch.object(oom_artifact, "observe_digest"):
        if bundle:
            oom_artifact.publish_bundle_completion(output, "fixture", [extra])
        else:
            oom_artifact.publish_completion(output, "fixture")
    assert json.loads(sidecar.read_text(encoding="utf-8")) == record
    for member in [output, extra] if bundle else [output]:
        original = member.read_bytes()
        member.write_bytes(original + b"!")
        assert not matches(output, "fixture")
        member.unlink()
        assert not matches(output, "fixture")
        member.write_bytes(original)
        assert matches(output, "fixture")


def test_hybrid_snapshot_requires_manifest_and_matching_digest(tmp_path: Path) -> None:
    """Reject absent metadata, unknown schema, unlisted inputs and changed snapshot bytes."""
    path = tmp_path / "recovery.json"
    snapshot = tmp_path / "weights"
    snapshot.write_bytes(b"0.15")
    with pytest.raises(FileNotFoundError):
        ga_execution.read_hybrid_manifest(tmp_path)
    path.write_text('{"schema": "unknown"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unsupported hybrid recovery manifest"):
        ga_execution.read_hybrid_manifest(tmp_path)
    files = {"weights": hashlib.sha256(b"0.15").hexdigest()}
    record = {"schema": "ga-hybrid-snapshot-v1", "files": files}
    path.write_text(json.dumps(record), encoding="utf-8")
    manifest = ga_execution.read_hybrid_manifest(tmp_path)
    assert manifest == record
    assert ga_execution.verify_snapshot_file(tmp_path, "weights", manifest) == snapshot
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ga_execution.verify_snapshot_file(tmp_path, "weights", {**manifest, "files": {}})
    snapshot.write_bytes(b"0.16")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ga_execution.verify_snapshot_file(tmp_path, "weights", manifest)


def test_stacking_cache_v2_column_order() -> None:
    """Read the historical v2 header and refuse a reordered pair of score columns."""
    from utils.stacking import cache_schema

    header = (
        "experiment_id,experiment_run,experiment_mode,execution_mode,data_source,dataset,"
        "attack_types_combined,augmentation_ratio,feature_selection_enabled,hyperparameters_enabled,"
        "data_augmentation_enabled,hyperparameter_mode,feature_set,classifier_type,model_name,model,"
        "exported_model_filename,n_features,n_samples_train,n_samples_test,accuracy,weighted_precision,"
        "weighted_recall,weighted_f1_score,macro_f1_score,per_class_f1_scores,fpr,fnr,elapsed_time_s,"
        "preprocessing_time_s,feature_selection_time_s,hyperparameter_optimization_time_s,"
        "training_time_s,inference_time_s,cv_method,rfe_ranking,hyperparameters,features_list,"
        "Hardware,cache_schema_version\n"
    )
    assert cache_schema.CACHE_SCHEMA_VERSION == 2
    assert list(cache_schema.read_csv_rows(io.StringIO(header), "fixture")) == []
    with pytest.raises(cache_schema.UnsupportedCacheSchemaError):
        list(cache_schema.read_csv_rows(io.StringIO(header.replace("fpr,fnr", "fnr,fpr")), "fixture"))


def _check_worker_binding(worker: object, task: object) -> None:
    """Check deserialized worker identity and task state in a child without running the worker."""
    from utils.stacking import run_budget, run_scheduler

    assert worker is run_scheduler._worker
    assert type(task) is run_budget.RunTask
    assert task == run_budget.RunTask(7, {"fold": 2}, 123)


def test_worker_and_task_survive_spawn() -> None:
    """Resolve historical pickle globals and pass trusted objects through a fresh interpreter."""
    import multiprocessing
    import pickle

    from utils.stacking import run_budget, run_scheduler

    worker = run_scheduler._worker
    task = run_budget.RunTask(7, {"fold": 2}, 123)
    assert pickle.loads(b"cutils.stacking.run_scheduler\n_worker\n.") is worker
    assert pickle.loads(b"cutils.stacking.run_budget\nRunTask\n.") is type(task)
    assert (worker.__module__, worker.__qualname__) == ("utils.stacking.run_scheduler", "_worker")
    assert (type(task).__module__, type(task).__qualname__) == ("utils.stacking.run_budget", "RunTask")
    child = multiprocessing.get_context("spawn").Process(target=_check_worker_binding, args=(worker, task))
    child.start()
    try:
        child.join(timeout=30)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join(timeout=5)
        child.close()


def test_recovery_decorators_retain_callable_contracts() -> None:
    """Expose the original signature, qualified name and documentation through both wrappers."""
    from utils.stacking.run_outcome import batch
    from utils.wgangp_generation_resume import locked_generation

    def operation(value: int, *, scale: int = 2) -> int:
        """Return a scaled fixture value without accessing recovery state."""
        return value * scale

    for decorate in (batch, locked_generation):
        wrapped = decorate(operation)
        assert wrapped.__wrapped__ is operation
        assert wrapped.__module__ == operation.__module__
        assert wrapped.__name__ == operation.__name__
        assert wrapped.__qualname__ == operation.__qualname__
        assert wrapped.__doc__ == operation.__doc__
        assert inspect.signature(wrapped) == inspect.signature(operation)
