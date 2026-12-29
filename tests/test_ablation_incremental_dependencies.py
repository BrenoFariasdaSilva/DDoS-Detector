"""Verify selective reuse against forced publications and failure recovery."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import ablation
from utils.ablation import incremental, reporting
from utils.ablation.configuration import resolve
from utils.ablation.dependencies import fingerprints
from utils.ablation.storage import MIB, workspace

ARGS = ["--no-plots", "--quiet"]
DATA = (
    "model_name,feature_set,execution_mode,accuracy,experiment_run,experiment_mode,augmentation_ratio,"
    "data_source,hyperparameter_mode\n"
    "m,Full Features,separate_files,0.5,1,original_only,0,Original,default\n"
    "m,PCA,separate_files,0.7,1,original_only,0,Original,default\n"
)


@pytest.fixture
def sites(tmp_path, monkeypatch):
    """Create independent local result files without invoking a producer."""
    monkeypatch.chdir(tmp_path)
    for name in ("left", "right"):
        source = Path("Datasets") / name / "Stacking/site_Results.csv"
        source.parent.mkdir(parents=True)
        source.write_text(DATA)
    assert ablation.main(ARGS) == 0
    return source


def _current(site=""):
    root = Path("Datasets") / site / "ablation"
    pointer = json.loads((root / "current.json").read_bytes())
    return root / pointer["locator"]["directory"]


def _tables():
    return {
        (site, p.name): sha256(p.read_bytes()).hexdigest()
        for site in ("left", "right", "")
        for p in _current(site).iterdir()
        if p.name not in ("manifest.json", "Datasets.csv", "Datasets.json")
    }


@pytest.mark.parametrize(
    "extra,changed",
    [
        (["--workers", "2"], {"execution"}),
        (["--execution-strategy", "streaming", "--memory-budget-mb", "256"], {"execution"}),
        (["--keep-last", "4"], {"maintenance"}),
        (["--resource-sampling-interval", "2"], {"telemetry"}),
        (["--no-latex"], {"reporting"}),
        (["--cross-dataset-compatibility", "descriptive"], {"cross_dataset"}),
        (["--metrics", "accuracy"], {"scientific", "cross_dataset"}),
    ],
)
def test_domains(extra, changed):
    """Separate operational, scientific and presentation controls."""

    def domains(flags):
        return fingerprints(resolve(flags), {"site": "digest"}, "revision")["fingerprints"]

    a, b = domains(ARGS), domains([*ARGS, *extra])
    assert len(a) == 7 and {key for key in a if a[key] != b[key]} == changed


def test_execution_only(sites, monkeypatch):
    """Keep an identical generation across purely operational changes."""
    before = _current()
    monkeypatch.setattr(incremental, "process", lambda *a: pytest.fail("unexpected analysis"))
    assert (
        ablation.main(
            [
                *ARGS,
                "--execution-strategy",
                "streaming",
                "--chunk-size",
                "5",
                "--keep-last",
                "4",
                "--no-resource-monitoring",
                "--workers",
                "2",
            ]
        )
        == 0
    )
    assert before == _current()


def test_one_source(sites, monkeypatch):
    """Reuse local matches but invalidate all dependent pooled statistics."""
    sites.write_text(DATA.replace("0.7", "0.9"))
    original = incremental.process
    calls = []

    def spy(site, *args):
        calls.append(site)
        return original(site, *args)

    with monkeypatch.context() as patch:
        patch.setattr(incremental, "process", spy)
        assert ablation.main(ARGS) == 0
    assert len(calls) == 1 and Path(calls[0]).name == "right"
    expected = _tables()
    assert ablation.main([*ARGS, "--force"]) == 0 and _tables() == expected


@pytest.mark.parametrize(
    "extra",
    [["--cross-dataset-compatibility", "descriptive"], ["--random-seed", "123"], ["--combined-report-mode", "compact"]],
)
def test_local_reuse(sites, extra, monkeypatch):
    """Require matching bypass and equivalence to a fresh recalculation."""
    with monkeypatch.context() as patch:
        patch.setattr(incremental, "process", lambda *a: pytest.fail("unexpected matching"))
        assert ablation.main([*ARGS, *extra]) == 0
    expected = _tables()
    assert ablation.main([*ARGS, *extra, "--force"]) == 0 and _tables() == expected


def test_format_replay(sites, monkeypatch):
    """Verify fresh combined references without rerunning scientific calculations."""
    args = [*ARGS, "--no-latex"]
    prior = _current()
    with monkeypatch.context() as patch:
        patch.setattr(incremental, "process", lambda *a: pytest.fail("unexpected analysis"))
        patch.setattr(reporting, "build", lambda *a: pytest.fail("unexpected statistics"))
        assert ablation.main(args) == 0
    assert prior != _current() and not (_current() / "Summary.tex").exists()
    for row in json.loads((_current() / "Datasets.json").read_bytes()):
        assert row["publication"]["locator"]["directory"] == _current(Path(row["dataset"]).name).name
    expected = _tables()
    assert ablation.main([*args, "--force"]) == 0 and _tables() == expected


def test_budget_adaptation(monkeypatch):
    """Reduce batch sizes without dropping rows when the process reaches its target."""
    with workspace(resolve(["--execution-strategy", "disk"])) as store:
        assert store
        assert (store.memory, store.budget, store.reserve) == (1024 * MIB, 4096 * MIB, 2048 * MIB)
        monkeypatch.setattr(store, "process", SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=store.memory)))
        store.batch()
        assert store.fetch == 1 and store.chunk <= 16


def test_unavailable_evidence(sites, monkeypatch, capsys):
    """Missing and corrupt individual evidence must trigger a scoped rebuild."""
    (_current("left") / "Observations.json").write_bytes(b"[]")
    original = incremental.process
    calls = []

    def spy(site, *args):
        calls.append(Path(site).name)
        return original(site, *args)

    with monkeypatch.context() as patch:
        patch.setattr(incremental, "process", spy)
        assert ablation.main(["--no-plots", "--verbose"]) == 0
    assert calls == ["left"]
    assert "Reusing verified local studies" in capsys.readouterr().err
    expected = _tables()
    assert ablation.main([*ARGS, "--force"]) == 0 and _tables() == expected


def test_no_json_rebuild(sites, monkeypatch, capsys):
    """CSV alone cannot restore typed nested scientific evidence."""
    Path("config.yaml").write_text("ablation: {reporting: {export_json: false}}")
    assert ablation.main(ARGS) == 0
    monkeypatch.setattr(incremental.runner, "restore", lambda *a: pytest.fail("CSV evidence reused"))
    Path("config.yaml").unlink()
    assert ablation.main(["--no-plots", "--verbose"]) == 0
    assert "JSON availability" in capsys.readouterr().err
    assert (_current() / "Effects.json").exists()
