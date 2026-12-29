"""Verify independent resource publication, attribution and safe expiration."""

import csv
import json
from pathlib import Path
import shutil

import pytest

import ablation
from utils.ablation.resources import history


@pytest.fixture
def sites(tmp_path, monkeypatch):
    """Create two independent historical result folders."""
    monkeypatch.chdir(tmp_path)
    paths = [Path("Datasets") / name for name in ("one", "two")]
    for site in paths:
        stage = site / "Stacking"
        stage.mkdir(parents=True)
        (stage / "example_Results.csv").write_text(
            "model_name,feature_set,execution_mode,accuracy\nprobe,all,combined_files,0.5\n"
        )
    return paths


def _current(root: Path) -> dict:
    return json.loads((root / "resources/current.json").read_bytes())


def test_incremental_and_exports(sites, capsys):
    """Retain fresh measurements without changing scientific output and suppress quiet diagnostics."""
    args = ["--no-plots", "--quiet"]
    root = Path("Datasets/ablation")
    assert ablation.main(args) == 0
    pointer = (root / "current.json").read_bytes()
    original = _current(root)
    assert not any((p / "ablation/resources").exists() for p in sites)
    assert ablation.main([*args, "--resource-samples", "--resource-plots"]) == 0
    assert capsys.readouterr().err == ""
    current = _current(root)
    assert current["execution_id"] != original["execution_id"] and len(current["entries"]) == 2
    assert pointer == (root / "current.json").read_bytes()
    execution = root / "resources/executions" / current["execution_id"]
    assert (execution / "plots/Resource_Usage.png").read_bytes().startswith(b"\x89PNG")
    with (execution / "Resource_Samples.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) >= 2
    assert json.loads((execution / "Resource_Summary.json").read_bytes())["snapshots_reused"] == 3
    assert not (execution.parent / original["execution_id"] / "Resource_Samples.csv").exists()
    assert (execution / "Storage_Summary.csv").is_file()
    assert (execution / "Resource_By_Dataset.csv").is_file()
    for artifact in (root / "resources").rglob("*"):
        if artifact.is_file():
            assert str(Path.cwd()).encode() not in artifact.read_bytes()
    for site in sites:
        shutil.rmtree(site / "Stacking")
    assert ablation.main(["--resources"]) == 0
    assert json.loads(capsys.readouterr().out)["execution_id"] == current["execution_id"]
    assert ablation.main(["--resource-history"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_local_only_expiry_and_disabled(sites, capsys, monkeypatch):
    """Coalesce duplicate execution ids and expire only owned resource evidence."""
    args = ["--no-plots", "--no-combined-report", "--quiet", "--resource-keep-last", "2"]
    root = sites[0] / "ablation"
    for _ in range(3):
        assert ablation.main(args) == 0
    assert not Path("Datasets/ablation").exists()
    assert len(list((root / "resources/executions").iterdir())) == 2
    assert len(list(root.glob("*s-*/manifest.json"))) == 1
    assert ablation.main(["--resource-history"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2
    index = _current(root)
    assert ablation.main([*args, "--no-resource-monitoring"]) == 0
    assert index == _current(root)
    now = history.time.time()
    monkeypatch.setattr(history, "time", type("Clock", (), {"time": lambda: now + 91 * 86400}))
    assert ablation.main(args) == 0
    assert len(_current(root)["entries"]) == 1
    assert len(list((root / "resources/executions").iterdir())) == 1


def test_unmanaged_history_and_links(sites, capsys, tmp_path):
    """Leave changed, redirected and unregistered content intact during pruning."""
    args = ["--no-plots", "--quiet", "--resource-keep-last", "1"]
    root = Path("Datasets/ablation")
    assert ablation.main(args) == 0
    initial = _current(root)
    run = root / "resources/executions" / initial["execution_id"]
    extra = run / "other.txt"
    extra.write_text("keep")
    assert ablation.main(args) == 0 and "resource export failed" in capsys.readouterr().err
    assert extra.read_text() == "keep" and initial == _current(root)
    extra.unlink()
    sample = run / "Resource_Summary.csv"
    external = tmp_path / "external"
    sample.rename(external)
    sample.symlink_to(external)
    assert ablation.main(args) == 0 and "resource export failed" in capsys.readouterr().err
    assert external.exists() and sample.is_symlink()
    assert initial == _current(root)


def test_config_and_selective_exports(sites, capsys):
    """Leave disabled exports absent and permit explicit CLI overrides."""
    Path("config.yaml").write_text("ablation: {resources: {export_summary: false, export_history: false}}")
    args = ["--no-plots", "--quiet"]
    assert ablation.main(args) == 0
    folder = Path("Datasets/ablation/resources")
    assert not folder.exists()
    assert ablation.main([*args, "--resource-summary"]) == 0
    assert not (folder / "Execution_History.csv").exists()
    assert ablation.main(["--resources", "--report-root", "Datasets/ablation"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert "architecture" not in row
    assert ablation.main(["--resource-keep-last", "0"]) == 2
    assert ablation.main(["--resource-max-age-days", "0"]) == 2


def test_failed_index_promotion_and_damaged_index(sites, monkeypatch, capsys):
    """Preserve the previous authoritative record when promotion fails."""
    args = ["--no-plots", "--quiet"]
    root = Path("Datasets/ablation")
    assert ablation.main(args) == 0
    folder = root / "resources"
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    original = history.os.replace

    def interrupt(src, dst):
        if Path(dst).resolve() == (folder / "current.json").resolve():
            raise OSError("interrupted")
        return original(src, dst)

    monkeypatch.setattr(history.os, "replace", interrupt)
    assert ablation.main(args) == 0 and "resource export failed" in capsys.readouterr().err
    assert before == {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    (folder / "current.json").write_text("{}")
    assert ablation.main(["--resources"]) == 2
    assert "Invalid resource index" in capsys.readouterr().err


@pytest.mark.parametrize("before", [True, False])
def test_recover_history_transaction(sites, monkeypatch, before):
    """Recover an orphaned new run or an interrupted deletion without collecting unrelated content."""
    args = ["--no-plots", "--quiet", "--resource-keep-last", "1"]
    root = Path("Datasets/ablation")
    assert ablation.main(args) == 0
    folder = root / "resources"
    runs = folder / "executions"
    previous = _current(root)["execution_id"]
    original = history.os.replace

    def interrupt(src, dst):
        if Path(dst).resolve() == (folder / "current.json").resolve():
            if not before:
                original(src, dst)
            raise KeyboardInterrupt
        return original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(history.os, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            ablation.main(args)
    assert (folder / "pending.json").is_file()
    assert len(list(runs.iterdir())) == 2
    assert (_current(root)["execution_id"] == previous) == before
    if not before:
        (runs / previous / "Resource_Summary.csv").unlink()
    unrelated = runs / "unknown"
    unrelated.mkdir()
    assert ablation.main(args) == 0
    assert not (folder / "pending.json").exists()
    assert set(runs.iterdir()) == {unrelated, runs / _current(root)["execution_id"]}


@pytest.mark.parametrize("output", [[], ["--output-dir", "custom"]])
def test_selected_combined_history(sites, capsys, output):
    """Select the same combined execution after switching away from individual storage."""
    args = ["--dataset-path", str(sites[0]), "--dataset-path", str(sites[1]), *output]
    assert ablation.main([*args, "--quiet", "--no-plots", "--no-combined-report"]) == 0
    assert ablation.main([*args, "--quiet", "--no-plots", "--combined-report"]) == 0
    root = Path("custom" if output else "Datasets") / "ablation"
    current = _current(root)["execution_id"]
    assert ablation.main(["--resources", *args]) == 0
    assert json.loads(capsys.readouterr().out)["execution_id"] == current
    assert ablation.main(["--resource-history", *args]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2
    assert ablation.main(["--resources", *args[:2], *output]) == 2
    assert "No resource measurements" in capsys.readouterr().err
