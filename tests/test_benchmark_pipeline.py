"""Verify benchmark controls, output equivalence and independent raw measurements."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import pytest
import yaml

from Scripts import benchmark_pipeline as pipeline, benchmark_worker
from utils import benchmark_options as controls, provenance_store
from utils.configuration import parse_yaml


@pytest.fixture
def profile(tmp_path, monkeypatch):
    """Keep all fixtures outside the measured checkout."""
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "choices with spaces.yaml"

    def write(data):
        path.write_text(yaml.safe_dump(data))
        return ["--config", str(path)]

    return write


def test_precedence(profile, monkeypatch):
    monkeypatch.setattr(controls, "available_cpu_budget", lambda: 4)
    assert controls.options(profile({})).provenance.enabled
    config = dict(
        benchmark=dict(profile="pipeline", trees=3, repetitions=2, warmups=2, workers=[2, 1]),
        provenance=dict(enabled=False),
    )
    args = profile(config)
    plan = controls.options(args)
    assert not plan.provenance.enabled and plan.repetitions == plan.warmups == 2
    override = controls.options(
        [
            *args,
            "--benchmark-profile",
            "scaling",
            "--benchmark-warmups",
            "0",
            "--benchmark-trees",
            "5",
            "--benchmark-workers",
            "1,3",
            "--enable-provenance",
        ]
    )
    assert override.warmups == 0 and override.profile == "scaling" and override.trees == 5
    assert override.provenance.enabled and override.workers == (1, 3)
    assert parse_yaml(yaml.safe_dump(config), yaml.safe_load) == {}
    assert not controls.options(
        [*profile({"provenance": {"enabled": True}}), "--disable-provenance"]
    ).provenance.enabled


@pytest.mark.parametrize(
    "fields",
    [
        {"workers": [2]},
        {"workers": [1, 1]},
        {"workers": [1, 9]},
        {"sizes": [127]},
        {"sizes": [50001]},
        {"sizes": [True]},
        {"sizes": "512"},
        {"trees": 0},
        {"seconds": True},
        {"warmups": 4},
        {"sample_ms": 9},
        {"repetitions": 0},
        {"profile": "production"},
        {"output": " "},
        {"output": "../outside"},
        {"worker": 2},
        {"output": str(controls.ROOT)},
        None,
    ],
)
def test_invalid_plan(profile, fields):
    with pytest.raises(ValueError):
        controls.options(profile({"benchmark": fields}))


def test_rejected_conflicts(profile, monkeypatch, tmp_path):
    monkeypatch.setattr(controls, "available_cpu_budget", lambda: 1)
    args = profile({})
    with pytest.raises(ValueError):
        controls.options([*args, "--benchmark-workers", "1,2"])
    with pytest.raises(ValueError):
        controls.options([*args, "--benchmark-trees", "1", "--benchmark-trees", "2"])
    with pytest.raises(SystemExit):
        controls.options([*args, "--enable-provenance", "--disable-provenance"])
    with pytest.raises(SystemExit):
        controls.options([*args, "--benchmark-sizes", "1,,2"])
    with pytest.raises(ValueError):
        controls.options([*args, "--provenance-policy", "strict", "--disable-provenance"])
    with pytest.raises(ValueError, match="original manifests"):
        controls.options([*args, "--provenance-policy", "strict", "--enable-provenance"])
    assets = tmp_path / "assets"
    assets.mkdir()
    args = profile(dict(benchmark={"profile": "complete"}, demo_setup=dict(assets=str(assets))))
    with pytest.raises(ValueError, match="Separate"):
        controls.options([*args, "--provenance-dir", str(assets / "wheels")])
    assert not list(assets.iterdir())


def test_summary_excludes_warmups_and_poor_samples():
    rows = [
        dict(case="fit", round=i, warmup=i == 0, wall_s=t, peak_sampled_rss_bytes=50, rss_quality="sampled")
        for i, t in enumerate([200.0, 1.0, 3.0])
    ]
    scores = pipeline.summary(rows, 2)["fit"]
    assert scores["wall_s"]["median"] == 2 and scores["wall_s"]["sample_sd"] == pytest.approx(2**0.5)
    assert scores["peak_sampled_rss_bytes"]["n"] == 2
    rows[1]["rss_quality"] = "sparse"
    assert "peak_sampled_rss_bytes" not in pipeline.summary(rows, 2)["fit"]
    for incomplete in [[], rows[:1], rows[:2], [*rows, rows[-1]]]:
        with pytest.raises(ValueError):
            pipeline.summary(incomplete, 2)


def test_output_drift_and_budget(profile, tmp_path):
    session = pipeline.Session(controls.options(profile({})), tmp_path)
    session.folder = tmp_path
    session.record(dict(case="first"), "same", dict(hash="ref"))
    with pytest.raises(ValueError, match="comparable"):
        session.record(dict(case="repeat"), "same", dict(hash="changed"))
    assert not (tmp_path / "repeat.json").exists()
    session.deadline = time.monotonic() - 1
    with pytest.raises(TimeoutError):
        session.run_case("expired", tmp_path, [])
    session.python = 'a $() path with "quotes"'
    assert session.launch("demo")[0] == session.python


def test_scaling_stability():
    first = benchmark_worker.scale(128, 1, 4)
    other = benchmark_worker.scale(128, 1, 4)
    assert first["identity"] == other["identity"]
    assert first["train"] == 96 and first["test"] == 32
    with pytest.raises(ValueError):
        benchmark_worker.scale(1000000, 1, 4)


def test_make_records_verified_pipeline(profile, tmp_path):
    output = tmp_path / "measured runs"
    args = profile(dict(benchmark=dict(profile="scaling", output=str(output), repetitions=1)))
    command = [
        "make",
        "--no-print-directory",
        "benchmark-pipeline",
        "PYTHON_CMD=" + sys.executable,
        "ARGS=" + shlex.join([*args, "--benchmark-profile", "pipeline"]),
    ]
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG")}
    result = subprocess.run(command, cwd=controls.ROOT, env=env, check=True, capture_output=True, text=True)
    report = json.loads(result.stdout)
    root = Path(report["directory"])
    assert root.parent == output.resolve() and report["cases"] == 6
    summary = json.loads((root / "summary.json").read_bytes())
    assert set(summary) == {"first", "warm", "interrupt", "resume", "analysis", "export"}
    folder = root / "round-1"
    first, warm, resume = [json.loads((folder / f"{key}.json").read_bytes()) for key in ("first", "warm", "resume")]
    assert first["identity"] == warm["identity"] == resume["identity"]
    assert first["fits"] == 1 and warm["fits"] == resume["fits"] == 0
    assert first["samples"] >= 1 and first["wall_s"] > 0 and first["cpu_s"] >= 0
    assert (folder / "interpreter.json").is_file()
    assert json.loads((folder / "profile.json").read_bytes())["provenance"]["directory"] == str(folder / "provenance")
    assert len(list((folder / "provenance").rglob("final.json"))) == 4
    manifests = tmp_path / ".local/state/ddos-detector/provenance"
    assert len(list(manifests.rglob("final.json"))) == 1
    assert provenance_store.verify(manifests, "strict")["status"] == "verified"
    children = provenance_store.verify(folder / "provenance", "compatibility")
    assert children["interrupted"] == 1 and children["cached"] == 2 and children["completed"] == 1
    owners = [m for p in manifests.rglob("final.json") if (m := provenance_store.read(p))["producer"] == "benchmark"]
    assert len(owners) == 1 and owners[0]["state"] == "completed" and len(owners[0]["evidence"]) >= 9
