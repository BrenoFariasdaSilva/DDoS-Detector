"""Phase ledger calibration with bounded fixtures and separately labeled mock limits."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import os
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import numpy as np
import psutil
import pytest

from utils.stacking import run_budget as budget
from utils.stacking import storage_capacity as storage
from utils.stacking.memory_telemetry import parse_rollup
from utils.stacking.run_budget import Reservation, RunBudget, RunTask, cpu_claim, decide


def test_linux_credit_is_a_fresh_lower_bound_not_an_aggregate_delta(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    row = dict(
        parse_rollup("Rss: 5000 kB\nAnonymous: 3200 kB\nPss_Anon: 2900 kB\nPrivate_Dirty: 2700 kB\n"),
        started=42.0,
        tgid=71,
        sampled_monotonic=time.monotonic(),
        rss_source="smaps_rollup",
    )
    monkeypatch.setattr(budget, "sample_process", lambda *args, **kwargs: row)
    assert budget.interpreter_private(71) == 2700 * 1024
    assert budget.observed_private(71, expected_start=42.0) == 900 * 1024
    assert budget.observed_private(71, expected_start=41.0) == 0
    assert budget.observed_private(72, expected_start=42.0) == 0
    assert budget.observed_private(71) == 0
    for field, value in [
        ("anonymous_bytes", None),
        ("private_dirty_bytes", 50_000_000),
        ("rss_source", "status"),
        ("sampled_monotonic", time.monotonic() - 60),
    ]:
        with patch.dict(row, {field: value}):
            assert budget.observed_private(71, expected_start=42.0) == 0
    operator = dict(
        rss_bytes=round(68.154 * 2**30),
        anonymous_bytes=round(25.260 * 2**30),
        private_dirty_bytes=round(25.121 * 2**30),
    )
    with patch.dict(row, operator):
        assert budget.observed_private(71, expected_start=42.0) == 0


def test_mixed_cpu_claim_and_gradient_stage_cap(monkeypatch):
    one = RunTask(2, None, 1, details={"classifier": "Gradient Boosting", "train_rows": 10000, "classes": 13})
    other = RunTask(6, None, 1, details={"classifier": "KNN"})
    assert cpu_claim(one, {}, 8, spawned=True) == 4
    disabled = {"stacking": {"gradient_boosting_performance": {"training_workers": 0}}}
    assert cpu_claim(one, disabled, 8, spawned=True) == 1
    assert cpu_claim(replace(one, details={**one.details, "phase": "prepare"}), {}, 8, spawned=True) == 1
    monkeypatch.setenv("DDOS_KNN_NATIVE_THREADS", "3")
    assert cpu_claim(other, {}, 8, spawned=True) == 3
    neural = replace(one, details={"classifier": "LSTM"})
    config = {"models": {"lstm": {"torch_threads": 2, "data_loader_workers": 3}}}
    assert cpu_claim(neural, config, 8, spawned=True) == 5
    bound = replace(
        neural, details={"classifier": "LSTM", "estimator_threads": {"torch_threads": 6, "data_loader_workers": 1}}
    )
    assert cpu_claim(bound, config, 8, spawned=True) == 7
    ensemble = replace(neural, details={"classifier": "StackingClassifier"})
    assert cpu_claim(ensemble, config, 8, spawned=True) == 8
    with patch("threadpoolctl.threadpool_info", return_value=[{"num_threads": 7}]):
        assert cpu_claim(neural, config, 8, spawned=False) == 7
    peer = Reservation(one, cpus=4)
    for cores, allowed in [(6, False), (7, True)]:
        result = decide(other, budget=RunBudget(2, 1, cores), active=[peer], cpus=3)
        assert result["required_cpus"] == 7 and result["allowed"] == allowed


def test_fractional_cpu_ancestor_and_missing_usage(tmp_path, monkeypatch):
    parent, child = tmp_path / "parent", tmp_path / "child"
    parent.mkdir()
    child.mkdir()
    monkeypatch.setattr(budget, "_groups", lambda: [parent, child])
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    (parent / "cpu.max").write_text("175000 100000")
    (child / "cpu.max").write_text("max 100000")
    result = budget.probe({}, tmp_path)
    assert result.cpus == 1 and result.evidence["quota_cpus"] == 1.75
    (child / "cpu.max").write_text("50000 100000")
    result = budget.probe({}, tmp_path)
    assert result.cpus == 1 and result.evidence["quota_cpus"] == 0.5
    for invalid in ("max 0", "0 100000", "", "no period"):
        (child / "cpu.max").write_text(invalid)
        with pytest.raises(budget.AdmissionError, match="cpu.max"):
            budget.probe({}, tmp_path)
    (child / "cpu.max").unlink()
    (parent / "memory.high").write_text("1000")
    (parent / "memory.current").write_text("-20")
    with pytest.raises(budget.AdmissionError, match="memory.high"):
        budget.probe({}, tmp_path)


def test_linux_quota_units_and_grace_are_conservative():
    def read(command, path, owner, block):
        assert command == 0x80000700 and path == b"fixture" and owner == 12
        record = block._obj
        record.valid = 15
        record.hard = 100
        record.soft = 80
        record.used = 1001
        record.ihard = 200
        record.files = 17
        return 0

    with patch("ctypes.CDLL", return_value=SimpleNamespace(quotactl=read)):
        assert storage._limits("fixture", False, 12) == (80 * 1024 - 1001, 183)


def test_visible_quotas_and_inode_limits(tmp_path, monkeypatch):
    mount = SimpleNamespace(mountpoint=str(tmp_path), device="fixture", opts="usrquota,grpquota")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(psutil, "disk_partitions", lambda **kwargs: [mount])
    with patch.object(storage, "_limits", side_effect=[(2000, 500), (1234, 200)]):
        stats = storage.constrain(tmp_path, 10**9)
    assert stats == {"free_bytes": 1234, "free_inodes": 200, "quota": "verified"}
    with patch.object(storage, "_limits", side_effect=PermissionError):
        assert storage.constrain(tmp_path, 10**9)["free_bytes"] == 0
    mount.opts = "prjquota"
    assert storage.constrain(tmp_path, 10**9)["quota"] == "unverified"
    mount.opts = "rw"
    assert storage.constrain(tmp_path, 100)["free_bytes"] == 100


def test_same_device_missing_parents_counted_once(tmp_path):
    output = tmp_path / "results"
    shared = budget.probe({}, output / "Array_Cache", output)
    assert shared.evidence["shared_missing_directories"] == 1
    task = RunTask(6, None, 10, 200, details={"output_bytes": 100})
    # One scratch file plus three outputs and two absent parent directories.
    result = decide(task, budget=shared)
    assert result["required_scratch_inodes"] == 6
    assert not output.exists()


def test_separate_disk_and_inode_constraints():
    fit = RunTask(2, None, 10, 300, details={"phase": "fit", "output_bytes": 200, "forest_archive_bytes": 100})
    evidence = {"scratch": {"free_inodes": 3}, "output": {"free_inodes": 3}}
    separate = RunBudget(10, 100, 1, evidence=evidence, output_bytes=200)
    assert decide(fit, budget=separate)["allowed"]
    for label in ("scratch", "output"):
        with patch.dict(evidence[label], {"free_inodes": 1}):
            result = decide(fit, budget=separate)
            assert result["reason"] == label + "_inodes capacity"
            assert "inodes" in str(budget.refusal(2, result))
    shared = replace(separate, scratch_bytes=300, output_bytes=None)
    assert not decide(fit, budget=shared)["allowed"]
    shared = replace(shared, evidence={"scratch": {"free_inodes": 6}})
    assert decide(fit, budget=shared)["allowed"]


def test_explicit_device_probe_and_unavailable_fail_closed():
    with patch.dict(
        sys.modules,
        {
            "torch": SimpleNamespace(
                cuda=SimpleNamespace(mem_get_info=lambda name: (10 if name == "cuda:1" else 20, 15))
            )
        },
    ):
        assert budget.accelerator_available("cuda:1") == 10
        assert budget.accelerator_available("cuda:0") is None
        assert budget.accelerator_available("mps") is None
    gpu = RunTask(2, None, 1, accelerator_bytes=10, details={"device": "cuda:1"})
    decision = decide(gpu, budget=RunBudget(1, 1, 1))
    assert decision["reason"] == "accelerator capacity unknown"
    assert decision["accelerator_device"] == "cuda:1"


@pytest.mark.parametrize("rows", [4096, 16384])
def test_disk_forest_archive_evidence(tmp_path, rows):
    """Actual sequential fit and temporary archive, not a production capacity estimate."""
    from classifiers.random_forest import fit_sequential
    from sklearn.ensemble import RandomForestClassifier
    from utils.stacking.disk_forest import write_disk_forest_bundle
    from utils.stacking.run_demand import estimate_fit

    params: dict = dict(n_estimators=3, n_jobs=1, random_state=42, oob_score=False, warm_start=False)
    config = {"stacking": {"memory_management": {"disk_forest_min_train_nbytes": 0}}}
    task = dict(
        classifier_name="Random Forest",
        dataset="fixture",
        feature_set="Full Features",
        expected_model="RandomForestClassifier",
        resource_parameters=params,
        augmentation_ratio=0.25,
    )
    estimate = estimate_fit(task, rows=rows, width=68, classes=13, config=config, dtype="float32")
    train = estimate.details["train_rows"]
    rng = np.random.RandomState(3)
    x = rng.normal(size=(train, 68)).astype(np.float32)
    y = rng.randint(0, 13, size=train)

    def allocate(*args, **kwargs):
        directory = tmp_path / "forest"
        directory.mkdir()
        return str(directory)

    observed: list[int] = []

    class Progress(nullcontext):
        def report_unit(self, count):
            observed.append(count)

    progress = Progress()
    with patch("builtins.print"):
        model = fit_sequential(
            RandomForestClassifier(**params),
            x,
            y,
            {},
            progress,
            config=config,
            feature_set="Full Features",
            classifier_name="Random Forest",
            augmentation_ratio=0.25,
            forest_dataset_file="fixture",
            raise_if_cancelled=lambda: None,
            get_array_nbytes=lambda array: array.nbytes,
            create_feature_process_temp_directory=allocate,
            cleanup_feature_process_directory=shutil.rmtree,
            format_training_feature_set=str,
            write_memory_phase_event=lambda *a, **k: None,
        )
    try:
        assert observed == [1, 2, 3]
        path = model.estimators_.path
        with zipfile.ZipFile(path) as archive:
            raw = sum(member.file_size for member in archive.infolist())
        actual = path.stat().st_size
        output = tmp_path / "bundle.joblib"
        write_disk_forest_bundle({"model": model}, output)
        limit = estimate.details["forest_archive_bytes"]
        assert actual <= limit and output.stat().st_size <= estimate.details["output_bytes"]
        print(
            f"Disk forest {train}x68 13 classes 3 trees: raw={raw}, archive={actual}, bound={limit},"
            f" published={output.stat().st_size}"
        )
    finally:
        model.estimators_.close()
    assert not (tmp_path / "forest").exists()


def test_directories_and_shared_lock_need_inodes(tmp_path):
    limits = budget.probe({}, tmp_path)
    pair = {
        "phase": "prepare",
        "spill_disk_bytes": 200,
        "source_spill_bytes": 100,
        "selected_spill_bytes": 100,
        "split_disk_bytes": 300,
    }
    assert storage.inode_demand(pair, 500, 0) == (11, 0)
    fit = RunTask(2, None, 1, 100, details={"phase": "fit", "forest_cast_disk_bytes": 100})
    other = RunTask(6, None, 1, details={"phase": "fit"})
    evidence = limits.evidence["scratch"]
    limits = replace(limits, cpus=2, memory_bytes=100, scratch_bytes=200)
    with patch.dict(evidence, {"free_inodes": 3}):
        result = decide(fit, budget=limits, active=[Reservation(other)])
        assert result["reason"] == "scratch_inodes capacity" and result["required_scratch_inodes"] == 4
        assert decide(other, budget=limits)["required_scratch_inodes"] == 1
        (tmp_path / "model.lock").touch()
        fresh = budget.probe({}, tmp_path)
        assert fresh.evidence["scratch"]["model_lock_present"]
        assert decide(fit, budget=replace(limits, evidence=fresh.evidence))["required_scratch_inodes"] == 3
