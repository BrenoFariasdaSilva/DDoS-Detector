"""Verify resource units, counter failures, isolation and lifecycle."""

import json
from pathlib import Path
import random
from threading import enumerate as threads
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

import ablation
from utils.ablation.configuration import resolve
from utils.ablation.resources.monitor import disk, measure, stage
from utils.ablation.resources.sampling import MIB, Sampler, percent


def test_core_convention_and_zero_duration(monkeypatch):
    """Two busy cores are 200 percent. Never divide by a zero interval."""
    assert percent(200, 100) == 200
    assert percent(100, 0) is None
    options = resolve([])
    monkeypatch.setattr("utils.ablation.resources.monitor.time.perf_counter_ns", lambda: 17)
    with measure(options), stage("empty"):
        pass
    assert options.resource_report["summary"]["average_process_cpu_percent"] is None
    assert options.resource_report["stages"][0]["process_cpu_percent"] is None


def test_sampled_rss_and_disappearing_child(tmp_path):
    """Record shared pages as summed RSS and distinguish an incomplete sample."""
    sampler = Sampler(resolve([]).resources, tmp_path)
    values = iter([4, 12, 5])
    child = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=10 * MIB))
    sampler.process = SimpleNamespace(
        memory_info=lambda: SimpleNamespace(rss=next(values) * MIB), children=lambda recursive: [child]
    )
    sampler.sample()
    sampler.sample()

    def missing():
        raise psutil.NoSuchProcess(13)

    child.memory_info = missing
    sampler.sample()
    summary = sampler.summary
    assert summary["peak_sampled_rss_mib"] == 12 and summary["peak_tree_rss_mib"] == 22
    assert summary["incomplete_tree"] and summary["final_rss_mib"] == 5
    assert sampler.samples == []


def test_missing_counters_and_system_opt_out(monkeypatch):
    """Omit private system context and leave unavailable physical reads undefined."""
    options = resolve(["--no-resource-include-system-context"])
    monkeypatch.setattr("utils.ablation.resources.sampling.psutil", None)
    with measure(options):
        pass
    summary = options.resource_report["summary"]
    assert summary["peak_sampled_rss_mib"] is None and summary["cpu_s"] >= 0
    assert not {"physical_cpus", "system_swap_used_mib", "system_cpu_percent", "available_mib"} & summary.keys()
    assert options.resource_report["disk"]["process_read_bytes"] is None


@pytest.mark.parametrize("bad", ["0", "-1", "inf", "nan", "0.001", "1e99"])
def test_invalid_sampling_interval(bad):
    """Prevent unsafe wait intervals."""
    with pytest.raises(ValueError):
        resolve(["--resource-sampling-interval", bad])


def test_interruption_and_rng(monkeypatch):
    """Preserve the scientific failure, thread state and both global RNGs."""
    options = resolve(["--resource-sampling-interval", "0.02"])

    def fail(self):
        raise OSError("private details")

    monkeypatch.setattr(Sampler, "sample", fail)
    previous = random.getstate()
    state = np.random.get_state()
    with pytest.raises(ValueError, match="analysis"):
        with measure(options):
            raise ValueError("analysis")
    assert previous == random.getstate()
    after = np.random.get_state()
    assert isinstance(state, tuple) and isinstance(after, tuple)
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    assert not any(thread.name == "ablation-resources" for thread in threads())
    assert options.resource_report["summary"]["sample_errors"] >= 2
    assert options.resource_report["summary"]["wall_s"] > 0
    assert "private details" not in json.dumps(options.resource_report)
    assert disk() is None


def test_attribution_and_reuse(tmp_path, monkeypatch):
    """Measure logical sizes once despite multiple scans and verify cache identity."""
    monkeypatch.chdir(tmp_path)
    site = Path("Datasets/one")
    source = site / "Stacking/example_Results.csv"
    source.parent.mkdir(parents=True)
    source.write_text("model_name,feature_set,execution_mode,accuracy\nprobe,all,combined_files,0.5\n")
    Path("config.yaml").write_text("ablation: {resources: {enabled: false, sampling_interval_seconds: 2}}")
    options = resolve(["--resource-monitoring", "--no-plots"])
    assert options.resources["enabled"] and options.resources["sampling_interval_seconds"] == 2
    assert "resources" not in options.config
    assert ablation.execute(options) == 0
    report = options.resource_report
    rows = report["stages"]
    assert {
        "hashing",
        "discovery",
        "parsing",
        "file_scan",
        "dataset",
        "normalization",
        "matching",
        "statistics",
        "export",
        "cleanup",
    } <= {r["stage"] for r in rows}
    assert {r["dataset"] for r in rows if r["dataset"]} == {str(site.resolve())}
    storage = report["disk"]
    files = list((site / "ablation/snapshots").glob("*/*"))
    size = sum(f.stat().st_size for f in files)
    assert storage["input_files"] == 1 and storage["input_bytes"] == source.stat().st_size
    assert storage["output_files"] == len(files)
    assert storage["output_bytes"] == storage["peak_staged_bytes"] == storage["retained_snapshot_bytes"] == size
    assert storage["dataset_output_bytes"] == {str(site.resolve()): size}
    pointer = site / "ablation/current.json"
    original = pointer.read_bytes()
    disabled = resolve(["--no-plots"])
    assert ablation.execute(disabled) == 0 and disabled.resource_report is None
    assert ablation.execute(options) == 0 and original == pointer.read_bytes()
    assert options.resource_report["disk"]["reused_snapshot_bytes"] == size
    assert options.resource_report["disk"]["output_files"] == 0


def test_category_flags_and_nested_context():
    """An inner measurement must restore the enclosing context."""
    options = resolve(
        [
            "--no-resource-monitor-disk",
            "--no-resource-monitor-memory",
            "--no-resource-monitor-cpu",
            "--no-resource-monitor-execution-time",
            "--no-resource-per-stage",
        ]
    )
    with measure(resolve([])):
        outer = disk()
        with measure(options), stage("skipped"):
            assert disk() is None
        assert disk() is outer
    assert options.resource_report["stages"] == []
    assert set(options.resource_report["summary"]) == {"sampling_interval_seconds", "sample_count"}


def test_retention_accounting_and_stage_privacy(tmp_path, monkeypatch):
    """Count only successfully removed files and avoid dataset labels on request."""
    monkeypatch.chdir(tmp_path)
    site = Path("Datasets/one")
    source = site / "Stacking/example_Results.csv"
    source.parent.mkdir(parents=True)
    source.write_text("model_name,feature_set,execution_mode,accuracy\nprobe,all,combined_files,0.5\n")
    options = resolve(["--no-plots", "--force", "--no-resource-per-dataset"])
    for _ in range(3):
        assert ablation.execute(options) == 0
    snapshots = site / "ablation/snapshots"
    before = sum(f.stat().st_size for f in snapshots.glob("*/*"))
    assert ablation.execute(options) == 0
    report = options.resource_report
    assert str(site.resolve()) not in json.dumps(report)
    remaining = sum(f.stat().st_size for f in snapshots.glob("*/*"))
    storage = report["disk"]
    assert storage["retained_snapshot_bytes"] == remaining
    assert storage["reclaimed_bytes"] == before + storage["output_bytes"] - remaining > 0


def test_worker_start_failure(monkeypatch):
    """Retain terminal samples without joining an unstarted thread."""

    def unavailable(self):
        raise RuntimeError("resource limit")

    monkeypatch.setattr("threading.Thread.start", unavailable)
    options = resolve([])
    with measure(options):
        pass
    summary = options.resource_report["summary"]
    assert summary["sampler_unavailable"] and summary["sample_count"] == 2


def test_retry_after_staging(tmp_path, monkeypatch, capsys):
    """A discarded first attempt cannot count as simultaneous or published files."""
    from utils.ablation import incremental
    from utils.ablation.snapshots import cleanup

    monkeypatch.chdir(tmp_path)
    site = Path("Datasets/one")
    source = site / "Stacking/example_Results.csv"
    source.parent.mkdir(parents=True)
    source.write_text("model_name,feature_set,execution_mode,accuracy\nprobe,all,combined_files,0.5\n")
    original = incremental.publish
    attempts = []

    def retry(*args, **kwargs):
        verify = kwargs["verify"]

        def changed():
            folders = (site / "ablation/snapshots").glob("*/*")
            attempts.append(sum(f.stat().st_size for f in folders))
            if len(attempts) == 1:
                raise incremental.Changed("retry")
            verify()

        kwargs["verify"] = changed
        return original(*args, **kwargs)

    def failed(*args, **kwargs):
        raise OSError("cleanup interrupted")

    monkeypatch.setattr(incremental, "publish", retry)
    monkeypatch.setattr(cleanup, "maintain", failed)
    options = resolve(["--no-plots"])
    assert ablation.execute(options) == 0 and len(attempts) == 2
    storage = options.resource_report["disk"]
    assert storage["peak_staged_bytes"] == max(attempts)
    assert storage["output_bytes"] == attempts[-1] > 0 and storage["snapshots_generated"] == 1
    assert storage["retained_snapshot_bytes"] is None and "maintenance failed" in capsys.readouterr().err


def test_nested_disabled_isolation():
    """Do not expose disabled measurements through an enclosing telemetry context."""
    outer = resolve([])
    with measure(outer):
        with measure(resolve(["--no-resource-monitoring"])), stage("private", "private"):
            assert disk() is None
        assert disk() is not None
    assert "private" not in json.dumps(outer.resource_report)
