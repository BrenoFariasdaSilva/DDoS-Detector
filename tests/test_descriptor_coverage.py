"""Cross-stage checks for projection recovery, allocation and the run inventory."""

import csv
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

import dataset_descriptor as d
from utils.descriptor_summary import SamplingSummary


def test_only_proven_empty_predictors_can_be_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "set_runtime_process_name", lambda *a, **k: None)
    options = d.parse_cli_args(["--tsne-drop-empty-columns"])
    assert options["tsne_drop_empty_columns"] is True
    path = tmp_path / "Monday.csv"
    path.write_text("x,empty[0],sometimes,Label\n" + "2,,1,Normal\n4,,2,Attack\n" * 20 + "3,,,Attack\n")
    scan = d._DescriptorCSV(path, {}, "test")
    assert scan.statistics(True)["rows_after_preprocessing"] == 0
    record: dict[str, Any] = {}
    assert scan.sample(32, 42, record) == (None, None)
    assert record["cleaning"]["all_missing_columns"] == ["empty[0]"]
    cfg = {"dataset_descriptor": options}
    scan = d._DescriptorCSV(path, cfg, "test")
    scan.rows = 3
    report = scan.statistics(True)
    assert report["rows_after_preprocessing"] == 0
    assert scan.population == 40
    audit: dict[str, Any] = dict(tsne_max_samples=40, perplexity=30)
    frame, labels = scan.sample(40, 42, audit)
    assert list(frame.columns) == ["x", "sometimes"]
    assert labels.value_counts().to_dict() == {"Normal": 20, "Attack": 20}
    assert audit["original_cleaning"]["removed_missing"] == 41
    assert audit["cleaning"]["removed_missing"] == 1
    assert audit["excluded_empty_predictors"] == ["empty[0]"]
    path.write_text("x,empty[0],sometimes,Label\n2,4,1,Normal\n")
    with pytest.raises(ValueError, match="empty columns changed"):
        list(scan.batches())


@pytest.mark.parametrize("body", ["1,,\n2,,\n", "1,,A\n2,3,\n"])
def test_empty_target_or_partially_missing_predictor_keeps_zero_population(tmp_path, body):
    path = tmp_path / "empty.csv"
    path.write_text("x,p,Label\n" + body)
    scan = d._DescriptorCSV(path, {"dataset_descriptor": {"tsne_drop_empty_columns": True}}, "test")
    scan.rows = 1
    scan.statistics(True)
    assert not scan.excluded and not scan.population


def test_expansion_rechecks_quotas_and_replays_the_same_rows():
    # A singleton flag in a nonconstant class requires a near-census sample.
    n = 160_000
    frame = pd.DataFrame({"x": np.arange(n) == 0})
    labels = pd.Series(["normal"] * n, name="Label")

    def sample(budget):
        audit = dict(tsne_max_samples=200_000, perplexity=30)
        result = d._sample_with_budget(lambda: [(frame, labels)], 2000, 42, audit, {}, budget, 1, n)
        return result, audit

    large = 4 * 2**30
    (selected, _), audit = sample(large)
    assert [tier["limit"] for tier in audit["search_tiers"]] == [150000, n]
    assert audit["selected"] == len(selected) == n
    result, deferred = sample(150000 * 8384)
    assert result == (None, None) and deferred["deferred_limit"] == n
    assert deferred["memory_limited"]
    assert audit["attempts"][-1]["classes"][0]["passed"]
    assert sample(large)[1]["positions_sha256"] == audit["positions_sha256"]


def test_inventory_reads_only_current_results_and_survives_failed_write(tmp_path, monkeypatch):
    plot_dir = tmp_path / "Data_Separability"
    plot_dir.mkdir()
    path = plot_dir / "TSNE_sampling_input.json"
    record = dict(
        source="input.csv",
        status="skipped",
        population=4000,
        selected=0,
        attempts=[dict(classes=[dict(label="X", passed=False, limiting_feature="a,b")])],
    )
    path.write_text(json.dumps(record))
    (plot_dir / "TSNE_sampling_historical.json").write_text(json.dumps(record))
    group = plot_dir / "group.json"
    group.write_text(json.dumps(dict(source="mixed", mode="binary", status="completed", selected=40)))
    out = tmp_path / "reports" / "summary.csv"
    summary = SamplingSummary(out)
    summary.files("demo", [tmp_path / "input.csv"], {})
    summary.add("demo", group)
    summary.add("demo", group)
    summary.publish()
    with out.open() as file:
        rows = {r["mode"]: r for r in csv.DictReader(file)}
    assert set(rows) == {"file", "binary"}
    assert json.loads(rows["file"]["limiting_features"]) == ["a,b"]
    assert rows["binary"]["selected"] == "40"
    old = out.read_bytes()
    monkeypatch.setattr(csv.DictWriter, "writerow", lambda *args: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError, match="full"):
        summary.publish()
    assert out.read_bytes() == old


def test_full_run_writes_one_decision_per_file_and_mode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "raw"
    source.mkdir()
    (source / "monday.csv").write_text("x,unused,Label\n" + "1,,Normal\n2,,Attack\n" * 20)
    cfg = d.get_default_config()
    cfg["dataset_descriptor"].update(
        datasets={"demo": [str(source)]},
        tsne_drop_empty_columns=True,
        tsne_max_iter=251,
        generate_table_image=False,
        descriptor_memory_mb=256,
    )
    cfg["execution"]["play_sound"] = False
    monkeypatch.setenv(d.SUPERVISED_ENV, "1")
    monkeypatch.setattr(d, "get_config", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(d, "parse_cli_args", lambda: {})
    monkeypatch.setattr(d, "set_runtime_process_name", lambda *args, **kwargs: None)
    monkeypatch.setattr(d, "setup_telegram_bot", lambda *args: None)
    monkeypatch.setattr(d, "send_telegram_message", lambda *args: None)
    monkeypatch.setattr(d, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.setattr(d, "finalize_multiprocessing_resources", lambda: None)
    monkeypatch.setattr(d.runtime_logging, "redirect_streams", lambda *args: None)
    d.main()
    summary = tmp_path / "Dataset_Description" / "TSNE_sampling_summary.csv"
    inventory = pd.read_csv(summary).set_index("mode")
    assert inventory.status.to_dict() == {"file": "completed", "binary": "completed", "multiclass": "skipped"}
    assert inventory.loc["file", "population"] == 40
    excluded = inventory.loc["file", "excluded_empty_predictors"]
    assert isinstance(excluded, str)
    assert json.loads(excluded) == ["unused"]
    assert len(list(source.rglob("TSNE_*.png"))) == 4
    monkeypatch.setattr(d, "generate_tsne_plot", lambda *args, **kwargs: pytest.fail("unexpected recomputation"))
    assert inventory.outcome.to_dict() == {"file": "generated", "binary": "generated", "multiclass": "not_applicable"}
    d.main()
    reused = pd.read_csv(summary).set_index("mode")
    assert reused.outcome.to_dict() == {"file": "reused", "binary": "reused", "multiclass": "not_applicable"}
    pd.testing.assert_frame_equal(inventory.drop(columns="outcome"), reused.drop(columns="outcome"))


def test_secondary_comment_prefixed_target_is_excluded(tmp_path):
    path = tmp_path / "dual.csv"
    path.write_text("x,#Category,Label\n1,0,Normal\n2,1,Attack\n")
    stream = d._DescriptorCSV(path, {}, "test")
    stream.statistics(True)
    assert stream.label == "Label"
    assert stream.predictors == ["x"]


def test_workspace_width_and_cgroup_parent_limit(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    assert d._sample_limit({}, 80, dict(tsne_max_samples=2000000)) == 1094166
    assert d._sample_limit({}, 82, dict(tsne_max_samples=2000000)) == 1076612
    root = Path("/sys/fs/cgroup")
    monkeypatch.setattr(d.psutil, "virtual_memory", lambda: SimpleNamespace(available=8000))
    monkeypatch.setattr(d, "read_cgroup_paths", lambda: [root / "parent/child"])
    readings = {root / "parent/memory.max": "5000", root / "parent/memory.current": "4200"}
    monkeypatch.setattr(Path, "read_text", lambda path: readings.get(path, "max"))
    assert d._descriptor_available() == 800
    stat = root / "parent/memory.stat"
    readings[stat] = "inactive_file 3000\nfile_dirty 900\nfile_writeback 100"
    assert d._descriptor_available() == 2800
    readings[stat] = "inactive_file 9000\nfile_dirty 0\nfile_writeback 0"
    assert d._descriptor_available() == 5000


def test_failed_search_inventory_uses_best_measured_attempt_and_preserves_errors(tmp_path):
    best = dict(
        size=50, allocation="constrained", classes=[dict(relative_error=0.08, limiting_feature="x", passed=False)]
    )
    later = dict(
        size=70, allocation="proportional", classes=[dict(relative_error=0.3, limiting_feature="y", passed=False)]
    )
    metadata = tmp_path / "failure.json"
    metadata.write_text(
        json.dumps(
            dict(status="skipped", outcome="search_exhausted", best_candidate=best, attempts=[best, later], selected=0)
        )
    )
    summary = SamplingSummary(tmp_path / "summary.csv")
    summary.add("demo", metadata)
    with pytest.raises(ValueError, match="bad input"):
        with summary.track_failure("other", "bad.csv"):
            raise ValueError("bad input")
    result = pd.read_csv(summary.path).set_index("dataset")
    assert result.loc["demo", "worst_class_agreement"] == pytest.approx(0.92)
    assert result.loc["demo", "best_size"] == 50
    assert result.loc["demo", "selected"] == 0
    assert result.loc["demo", "allocation"] == "constrained"
    assert json.loads(str(result.loc["demo", "limiting_features"])) == ["x"]
    assert result.outcome.to_dict() == {"demo": "search_exhausted", "other": "failed"}
