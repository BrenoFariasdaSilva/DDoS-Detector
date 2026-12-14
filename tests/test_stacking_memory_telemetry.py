"""Deterministic accounting evidence and bounded kernel probes for Stacking."""

from __future__ import annotations

from contextlib import contextmanager, suppress
import json
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import pytest

from utils.stacking import memory_telemetry as mt
from utils.stacking import run_budget

MIB = 1 << 20
GIB = 1 << 30


def test_rounded_operator_rollup_is_not_a_private_demand_estimate(monkeypatch, tmp_path):
    """Reconstruct KiB solely from rounded GiB. Original kernel precision is unavailable."""
    supplied = dict(
        Rss=68.154,
        Pss=68.148,
        Pss_Anon=25.260,
        Pss_File=42.888,
        Pss_Shmem=0.0,
        Shared_Clean=0.007,
        Shared_Dirty=0.0,
        Private_Clean=43.025,
        Private_Dirty=25.121,
        Anonymous=25.260,
        Swap=0.266,
        SwapPss=0.266,
    )
    rollup = "\n".join(f"{field}: {round(gib * 2**20)} kB" for field, gib in supplied.items())
    values = mt.parse_rollup(rollup)
    assert values["private_clean_bytes"] == round(43.025 * 2**20) * 1024
    assert values["uss_bytes"] == values["private_clean_bytes"] + values["private_dirty_bytes"]
    assert values["uss_bytes"] / GIB == pytest.approx(68.146, abs=0.0005)
    assert values["pss_file_bytes"] / values["pss_bytes"] == pytest.approx(0.6293, abs=0.0001)
    assert values["pss_shmem_bytes"] == 0
    assert values["swap_bytes"] == values["swap_pss_bytes"] == round(0.266 * 2**20) * 1024
    # These host figures were supplied in exact KiB; no simultaneous cgroup
    # observations or worker commitments were supplied with this snapshot.
    host = SimpleNamespace(total=131226100 * 1024, available=100616400 * 1024)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: host)
    monkeypatch.setattr(run_budget, "_groups", lambda: [])
    result = run_budget.probe({"memory_watcher": {"system_memory_threshold_percent": 90}}, tmp_path)
    assert result.memory_bytes == 89593640960
    assert result.evidence["host_headroom_bytes"] == result.evidence["effective_memory_bytes"] == result.memory_bytes
    assert result.evidence["host_used_bytes"] == host.total - host.available
    assert f"{result.memory_bytes/GIB:.3f}" == "83.441"
    report = dict(
        values,
        sampled_monotonic=time.monotonic(),
        status="available",
        host_total_bytes=host.total,
        host_available_bytes=host.available,
    )
    suffix = mt.memory_suffix(report)
    for field in ("Process RSS: 68.154", "PSS: 68.148", "USS: 68.146", "Anonymous: 25.260", "File PSS: 42.888"):
        assert field in suffix
    assert "GiB" in suffix and "83.441" not in suffix


def test_partial_rollups_reject_invalid_units_and_do_not_infer_private():
    sample = mt.parse_rollup(
        "Rss: 10 kB\nPrivate_Clean: 6 kB\nSwap: -4 kB\nPss: 7 MB\nPss_File: ? kB\n"
        "Shared_Hugetlb: 2048 kB\nPrivate_Hugetlb: 4096 kB\nAnonHugePages: 0 kB\n"
    )
    assert sample["rss_bytes"] == 10240
    assert sample["private_clean_bytes"] == 6144
    assert sample["shared_hugetlb_bytes"] == 2 * MIB
    assert sample["private_hugetlb_bytes"] == 4 * MIB
    for key in ("uss_bytes", "pss_bytes", "pss_file_bytes", "swap_bytes", "anonymous_bytes"):
        assert sample[key] is None


def test_mocked_linux_identity_status_and_shared_cgroup(monkeypatch, tmp_path):
    """No real process or cgroup is read by this fixture."""
    proc = tmp_path / "proc"
    leader = proc / "70"
    thread = proc / "71"
    group = tmp_path / "cgroup"
    child = group / "child"
    for p in (leader, thread, child):
        p.mkdir(parents=True)
    (leader / "status").write_text("Tgid:\t70\nVmRSS: 488 kB\nRssAnon: 31 kB\nRssFile: 400 kB\nRssShmem: 57 kB\n")
    (thread / "status").write_text("Tgid:\t70\n")
    (leader / "smaps_rollup").write_text("Rss: 500 kB\nPss: 300 kB\nAnonymous: 32 kB\nPrivate_Dirty: 30 kB\n")
    (leader / "cgroup").write_text("0::/child\n")
    (group / "memory.current").write_text("5000000")
    (group / "memory.max").write_text("10000000")
    (group / "memory.high").write_text("max")
    (child / "memory.current").write_text("2400000")
    (child / "memory.max").write_text("max")
    (child / "memory.high").write_text("6000000")
    (child / "memory.stat").write_text("anon 1000000\nfile 1400000\nshmem 4096\nfile_dirty 811\nfile_writeback 41\n")
    monkeypatch.setattr(mt, "_PROC", proc)
    monkeypatch.setattr(mt, "_CGROUP", group)
    monkeypatch.setattr(mt.sys, "platform", "linux")
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(create_time=lambda: 42.0))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=100 * GIB, available=99 * GIB))
    first = mt.sample_process(70, expected_start=42.0, threshold_percent=90)
    second = mt.sample_process(71, expected_start=42.0, threshold_percent=90)
    assert first["tgid"] == second["tgid"] == 70
    assert first["rss_bytes"] == 500 * 1024 and first["rss_file_bytes"] == 400 * 1024
    assert first["anonymous_bytes"] == 32 * 1024 and first["rss_anon_bytes"] == 31 * 1024
    assert first["rss_shmem_bytes"] == 57 * 1024 and first["pss_file_bytes"] is None
    assert first["effective_memory_bytes"] == 3000000
    local = first["cgroups"][-1]
    assert [
        local[name + "_bytes"] for name in ("current", "anon", "file", "shmem", "file_dirty", "file_writeback")
    ] == [2400000, 1000000, 1400000, 4096, 811, 41]
    totals = mt.aggregate([first, second, first])
    assert totals["process_count"] == 1 and totals["pss_bytes"] == 300 * 1024
    assert totals["rss_sum_bytes"] == 500 * 1024 and "cgroups" not in totals
    # External activity changes cgroup headroom, not this process measurement.
    (group / "memory.current").write_text("8999999")
    latest = mt.sample_process(70, threshold_percent=90)
    assert latest["effective_memory_bytes"] == 1 and latest["pss_bytes"] == first["pss_bytes"]
    (child / "memory.current").unlink()
    assert mt.sample_process(70, threshold_percent=90)["effective_memory_bytes"] is None
    (leader / "smaps_rollup").unlink()
    partial = mt.sample_process(70)
    assert partial["rss_bytes"] == 488 * 1024
    assert partial["pss_bytes"] is None and partial["anonymous_bytes"] is None
    assert "Anonymous: unavailable" in mt.memory_suffix(partial)
    assert mt.sample_process(70, expected_start=41.0)["tgid"] is None
    with patch.object(
        psutil,
        "Process",
        side_effect=[SimpleNamespace(create_time=lambda: 42.0), SimpleNamespace(create_time=lambda: 43.0)],
    ):
        assert mt.sample_process(70)["rss_bytes"] is None
    (thread / "status").unlink()
    assert mt.sample_process(71)["tgid"] is None


def test_incomplete_stale_and_reused_identities_are_not_summed(monkeypatch):
    one = dict(tgid=5, started=2.0, sampled_monotonic=time.monotonic(), status="available", rss_bytes=6, pss_bytes=5)
    inline = dict(one, run_id=6)
    assert mt.aggregate([dict(one, run_id=2), inline])["process_count"] == 1
    assert mt.aggregate([one, dict(one, tgid=10, pss_bytes=None)])["pss_bytes"] is None
    assert mt.aggregate([one, dict(one, started=3.0)])["pss_bytes"] is None
    stale = dict(one, sampled_monotonic=time.monotonic() - 60.0)
    assert mt.aggregate([stale])["pss_bytes"] is None
    assert "stale" in mt.memory_suffix(stale)
    for error in (psutil.NoSuchProcess(5), psutil.AccessDenied(5), PermissionError()):
        with patch.object(psutil, "Process", side_effect=error):
            report = mt.sample_process(os.getpid())
        assert report["rss_bytes"] is None
        assert mt.aggregate([report])["incomplete_count"] == 1
    monkeypatch.setattr(mt.sys, "platform", "darwin")
    probe = SimpleNamespace(
        create_time=lambda: 3.0,
        memory_info=lambda: SimpleNamespace(rss=100, vms=150),
        memory_full_info=lambda: SimpleNamespace(uss=81),
    )
    monkeypatch.setattr(psutil, "Process", lambda pid: probe)
    report = mt.sample_process(5)
    assert report["uss_bytes"] == 81 and report["pss_bytes"] is None
    assert report["anonymous_bytes"] is None and report["cgroups"] == []


def test_bounded_probe_rejects_invalid_pid_and_excessive_reads(tmp_path):
    huge = tmp_path / "oversized"
    huge.write_bytes(b" " * (mt._READ_LIMIT + 1))
    assert mt._read(huge) is None
    with patch.object(Path, "open", side_effect=PermissionError):
        assert mt._read(huge) is None
    with patch.object(mt, "_read", side_effect=AssertionError):
        assert mt.sample_process(0)["tgid"] is None
    invalid_limit = mt.sample_process(os.getpid(), threshold_percent=float("nan"))
    assert invalid_limit["host_headroom_bytes"] is None
    json.dumps(invalid_limit, allow_nan=False)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-native thread IDs and TGIDs")
def test_linux_real_thread_resolves_to_leader_once_and_can_exit():
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        assert thread.native_id and thread.native_id != os.getpid()
        tid = thread.native_id
        leader = mt.sample_process(os.getpid())
        worker = mt.sample_process(tid, expected_start=leader["started"])
        assert leader["tgid"] == worker["tgid"] == os.getpid()
        combined = mt.aggregate([leader, worker, leader])
        assert combined["process_count"] == 1
        assert combined["rss_sum_bytes"] == worker["rss_bytes"]
        assert combined["pss_bytes"] == worker["pss_bytes"]
    finally:
        stop.set()
        thread.join(5)
    # Python join can return before the Linux task disappears from procfs.
    deadline = time.monotonic() + 5
    while Path(f"/proc/{tid}").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert mt.sample_process(tid)["tgid"] is None
    assert mt.sample_process(os.getpid())["tgid"] == os.getpid()


def test_current_platform_single_process():
    report = mt.sample_process(os.getpid(), expected_start=psutil.Process().create_time())
    assert report["tgid"] == os.getpid()
    assert report["rss_bytes"] > 0 and report["sampled_at"]
    assert report["started"] == psutil.Process().create_time()
    assert report["host_total_bytes"] >= report["host_available_bytes"] > 0
    assert report["host_used_bytes"] == report["host_total_bytes"] - report["host_available_bytes"]
    json.dumps(report, allow_nan=False)
    # Keep benchmarks descriptive. Host load and mapping count affect latency.
    process = psutil.Process()
    readings: dict[str, list[float]] = {"baseline": [], "sample": []}
    for _ in range(32):
        start = time.perf_counter_ns()
        process.memory_info()
        psutil.virtual_memory()
        end = time.perf_counter_ns()
        mt.sample_process(process.pid, expected_start=report["started"], threshold_percent=90)
        sampled = time.perf_counter_ns()
        readings["baseline"].append((end - start) / 1000)
        readings["sample"].append((sampled - end) / 1000)
    print(
        "Current process memory probe (microseconds)",
        json.dumps(
            {
                name: {"median": round(statistics.median(data), 1), "p95": round(sorted(data)[30], 1)}
                for name, data in readings.items()
            }
        ),
    )


FILE_SIZE = 12 * MIB
ANON_SIZE = 3 * MIB


def _mapping_child(path: Path, connection):
    """Fault controlled allocations only after taking a process baseline."""
    pages = mmap.PAGESIZE
    with connection, path.open("rb") as source:
        connection.send("ready")
        if connection.recv() == "stop":
            return
        private = bytearray(ANON_SIZE)
        for offset in range(0, len(private), pages):
            private[offset] = 1
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as shared:
            assert sum(shared[offset] for offset in range(0, FILE_SIZE, pages)) == FILE_SIZE // pages
            connection.send("mapped")
            if connection.recv() == "stop":
                return
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as copied:
            for offset in range(0, FILE_SIZE, pages):
                copied[offset] = 2
            connection.send("copied")
            connection.recv()
            assert private[0] == 1


@contextmanager
def _child(path: Path):
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(target=_mapping_child, args=(path, child))
    worker.start()
    child.close()
    try:
        assert parent.poll(30) and parent.recv() == "ready"
        yield worker.pid, parent
    finally:
        if worker.is_alive():
            with suppress(BrokenPipeError, EOFError, OSError):
                parent.send("stop")
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
        parent.close()
        assert worker.exitcode == 0


@pytest.mark.skipif(sys.platform != "linux", reason="requires real Linux smaps_rollup and TGID")
def test_linux_mapping_attribution(tmp_path):
    """Compare a private-clean mapping, two readers and private copy-on-write."""
    path = tmp_path / "bounded-map"
    with path.open("wb") as target:
        for _ in range(FILE_SIZE // MIB):
            target.write(b"\x01" * MIB)
        target.flush()
        os.fsync(target.fileno())
    with _child(path) as (p1, c1), _child(path) as (p2, c2):
        before = mt.sample_process(p1)
        baseline = mt.sample_process(p2)
        if before["pss_file_bytes"] is None:
            pytest.skip("Linux kernel or permissions do not expose Pss_File")
        c1.send("map")
        assert c1.poll(15) and c1.recv() == "mapped"
        alone = mt.sample_process(p1)
        c2.send("map")
        assert c2.poll(15) and c2.recv() == "mapped"
        shared = mt.sample_process(p1)
        peer = mt.sample_process(p2)
        aggregate = mt.aggregate([shared, shared, peer])
        assert aggregate["process_count"] == 2
        assert aggregate["pss_bytes"] == shared["pss_bytes"] + peer["pss_bytes"]
        assert aggregate["rss_sum_bytes"] - aggregate["pss_bytes"] > FILE_SIZE * 0.8
        assert alone["anonymous_bytes"] - before["anonymous_bytes"] >= ANON_SIZE * 0.75
        assert alone["rss_bytes"] - before["rss_bytes"] >= (FILE_SIZE + ANON_SIZE) * 0.8
        # On tmpfs Linux reports page-cache data under Pss_Shmem. Clean
        # private-file assertions are meaningful only on a regular filesystem.
        if (alone["pss_shmem_bytes"] or 0) - (before["pss_shmem_bytes"] or 0) > FILE_SIZE * 0.75:
            pytest.skip("run with disk-backed pytest --basetemp to exercise Pss_File")
        assert alone["private_clean_bytes"] - before["private_clean_bytes"] >= FILE_SIZE * 0.75
        assert alone["pss_file_bytes"] - before["pss_file_bytes"] >= FILE_SIZE * 0.75
        assert alone["pss_file_bytes"] - shared["pss_file_bytes"] > FILE_SIZE * 0.3
        assert shared["shared_clean_bytes"] - alone["shared_clean_bytes"] > FILE_SIZE * 0.75
        both = shared["pss_file_bytes"] - before["pss_file_bytes"] + peer["pss_file_bytes"] - baseline["pss_file_bytes"]
        assert both == pytest.approx(FILE_SIZE, abs=2 * MIB)
        c1.send("copy")
        assert c1.poll(15) and c1.recv() == "copied"
        copied = mt.sample_process(p1)
        assert copied["anonymous_bytes"] - shared["anonymous_bytes"] > FILE_SIZE * 0.75
        assert copied["private_dirty_bytes"] - shared["private_dirty_bytes"] > FILE_SIZE * 0.75
        with path.open("rb") as source:
            assert source.read(1) == b"\x01"
        evidence = {
            name: {
                field: row[field]
                for field in (
                    "host_used_bytes",
                    "host_available_bytes",
                    "rss_bytes",
                    "uss_bytes",
                    "pss_anon_bytes",
                    "pss_shmem_bytes",
                    "pss_bytes",
                    "pss_file_bytes",
                    "anonymous_bytes",
                    "private_clean_bytes",
                    "private_dirty_bytes",
                    "shared_clean_bytes",
                )
            }
            for name, row in (("before", before), ("one", alone), ("two", shared), ("peer", peer), ("copy", copied))
        }
        print("Linux mapping observations", json.dumps(dict(evidence, aggregate=aggregate), sort_keys=True))
    assert mt.sample_process(p1)["tgid"] is None


def test_read_only_cli_requires_leader_start_and_ownership(monkeypatch, capsys):
    import subprocess

    uid = 1001
    monkeypatch.setattr(os, "getuid", lambda: uid, raising=False)
    monkeypatch.setattr(mt.sys, "platform", "linux")
    monkeypatch.setattr(mt, "_read", lambda path: "Tgid: 51" if path.name == "status" else None)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=10 * GIB, available=8 * GIB))
    users = SimpleNamespace(real=uid, effective=uid)
    process = SimpleNamespace(create_time=lambda: 42.0, uids=lambda: users)
    monkeypatch.setattr(psutil, "Process", lambda pid: process)
    args = ["52", "--tgid", "51", "--started", "42"]
    with patch.object(subprocess, "run", return_value=SimpleNamespace(stdout="free -h sample")) as free:
        mt.main(args + ["--json"])
        report = json.loads(capsys.readouterr().out)
        assert report["tgid"] == 51 and report["free_h"] == "free -h sample"
        mt.main(args)
        text = capsys.readouterr().out
        assert "TGID: 51" in text and "host_headroom: 7.000 GiB" in text
        assert "Anonymous: unavailable" in text and "cgroup v2 unavailable" in text
        with pytest.raises(SystemExit):
            mt.main([*args[:-1], "41"])
        with pytest.raises(SystemExit):
            mt.main(["52", "--tgid", "52", "--started", "42"])
        users.effective += 1
        with pytest.raises(SystemExit):
            mt.main(args)
        assert free.call_count == 2
        capsys.readouterr()


@pytest.mark.skipif(sys.platform != "linux", reason="Real Linux procfs and Unix process identity")
def test_linux_operator_probe_read_only(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    leader = psutil.Process()
    mt.main([str(leader.pid), "--tgid", str(leader.pid), "--started", str(leader.create_time()), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["tgid"] == leader.pid and report["rss_bytes"] > 0
    assert not list(tmp_path.iterdir())


def test_watcher_schema_and_measurement_scope(tmp_path, monkeypatch):
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO
    import runpy

    monkeypatch.chdir(tmp_path)
    script = Path(__file__).resolve().parents[1] / "Scripts" / "memory_watcher.py"
    output = StringIO()
    with redirect_stdout(output), redirect_stderr(output), patch("Logger.Logger", return_value=output):
        watcher = runpy.run_path(str(script))
    process = psutil.Process()
    args = SimpleNamespace(
        target_pid=process.pid,
        target_create_time=process.create_time(),
        capture_process_tree=True,
        system_memory_threshold_percent=90,
    )
    assert watcher["get_target_process"](process.pid, process.create_time() + 0.125)[0] is None
    with patch.object(process, "children", return_value=[]):
        row, children, error = watcher["build_sample_record"](args, process, {}, None)
    assert error is None and not children
    report = row["target_memory"]
    assert report["tgid"] == process.pid
    assert row["target_rss_bytes"] == report["rss_bytes"] > 0
    assert row["target_vms_bytes"] == report["vms_bytes"]
    assert row["target_uss_bytes"] == report["uss_bytes"]
    assert row["target_swap_bytes"] == report["swap_bytes"]
    assert row["tree_memory"]["process_count"] == 1
    assert row["tree_memory"]["pss_bytes"] == report["pss_bytes"]
    assert row["system_memory_used_percent"] == report["host_percent"]
    assert row["recursive_child_process_nondedup_rss_bytes"] == 0
    json.dumps(row, allow_nan=False)

    # A child that exits during the walk makes the sum unavailable.
    child = psutil.Process()
    with (
        patch.object(process, "children", return_value=[child]),
        patch.object(child, "create_time", side_effect=psutil.NoSuchProcess(child.pid)),
    ):
        row, children, error = watcher["build_sample_record"](args, process, {}, None)
    assert error is None and len(children) == 1
    assert row["recursive_child_process_nondedup_rss_bytes"] is None
    assert row["tree_memory"]["incomplete_count"] == 1
    assert row["tree_memory"]["rss_sum_bytes"] is None
