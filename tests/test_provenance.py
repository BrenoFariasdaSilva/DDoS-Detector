"""Cross-process evidence and recovery boundaries with disposable producers."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from utils import provenance as run
from utils import provenance_store as store

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = """
import os, random, sys
from pathlib import Path
from utils import provenance
from utils.oom_supervisor import maybe_supervise

random.seed(123)
before = random.getstate()
maybe_supervise(__file__, "pca")
assert before == random.getstate()
provenance.record_features(["private-column", "y"])
provenance.record_split(range(12), range(12,16), seed=42)
provenance.record_hpo({"source_sha256":"a"*64, "seed":42, "secret":"private-key"}, "b"*64)
if os.getenv("ACTION") == "interrupt":
    raise SystemExit(75)
if os.getenv("ACTION") == "crash":
    os._exit(86)
result = Path("legacy")
if result.exists():
    provenance.record_cache_hit(complete=True)
else:
    result.write_text(str(random.random()))
provenance.record_output(result)
print(result.read_text())
"""


def launch(tmp_path, *flags, action="", code=0, yaml=""):
    script = tmp_path / "pca.py"
    script.write_text(PROGRAM)
    (tmp_path / "input file").write_text("private-row")
    (tmp_path / "config.yaml").write_text("telegram: {token: private-key}\n" + yaml)
    argv = [
        sys.executable,
        str(script),
        "--dataset_path",
        "input file",
        "--seed=43",
        "--provenance-dir",
        "run store",
        *flags,
    ]
    env = dict(
        PATH=os.environ["PATH"],
        HOME=str(tmp_path),
        PYTHONPATH=str(ROOT),
        ACTION=action,
        DDOS_DETECTOR_OOM_SUPERVISED="1",
        DDOS_DETECTOR_OOM_EXECUTION_ID="private-run",
    )
    proc = subprocess.run(argv, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert proc.returncode == code, proc.stderr
    assert "Provenance finalization failed" not in proc.stderr
    return proc.stdout.strip()


def test_interrupted_crash_and_replay(tmp_path):
    """A boot restart reuses the opaque logical ID, never the dead attempt's record."""
    root = tmp_path / "run store"
    launch(tmp_path, action="crash", code=86)
    launch(tmp_path, action="interrupt", code=75)
    assert launch(tmp_path) == launch(tmp_path) == "0.052363598850944326"
    assert len(list(root.iterdir())) == 1
    summary = store.verify(root, "compatibility")
    assert [summary[key] for key in ("attempts", "unfinished", "interrupted", "completed", "cached")] == [4, 1, 1, 1, 1]
    for path in root.rglob("*.json"):
        assert "private-" not in path.read_text()
        assert str(tmp_path) not in path.read_text()
        record = store.read(path)
        if record["state"] == "started":
            assert record["cli"] == {"seed": 43}
            assert record["source"]["entry_sha256"] == store.file_digest(tmp_path / "pca.py")
        elif record["state"] == "cached":
            assert record["original_training_revision"] is None and record["cache_hits"] == 1
            assert [event["role"] for event in record["evidence"]] == [
                "declared_input",
                "features",
                "holdout",
                "tuning",
                "cache",
                "output",
            ]


@pytest.mark.parametrize("first,second", [(False, False), (False, True), (True, False), (True, True)])
def test_modes_share_historical_results(tmp_path, first, second):
    """No direction of a toggle can partition the producer cache."""
    root = tmp_path / "run store"

    def execute(on):
        return launch(
            tmp_path,
            "--enable-provenance" if on else "--disable-provenance",
            yaml=f"provenance: {{enabled: {str(not on).lower()}}}",
        )

    assert execute(first) == "0.052363598850944326"
    previous = {path: path.read_bytes() for path in root.rglob("*.json")}
    result = tmp_path / "legacy"
    modified = result.stat().st_mtime_ns
    assert execute(second) == "0.052363598850944326"
    assert result.stat().st_mtime_ns == modified
    assert all(path.read_bytes() == data for path, data in previous.items())
    assert store.verify(root, "compatibility")["attempts"] == int(first) + int(second)
    assert root.exists() == (first or second)


def test_disabled_does_not_resolve_storage_or_consume_inputs(tmp_path, monkeypatch):
    (tmp_path / "run store").write_text("existing file")
    (tmp_path / "legacy").write_text("historical")
    assert launch(tmp_path, yaml="provenance: {enabled: false}") == "historical"
    monkeypatch.setattr(run, "_active", None)
    monkeypatch.setattr(store, "file_digest", lambda path: pytest.fail("unexpected hash"))
    run.record_input(tmp_path)
    run.record_output(tmp_path)
    run.record_features(iter(()))
    run.record_split(iter(()), iter(()))
    assert not run.enabled()


def test_order_and_snapshot_identity(tmp_path, monkeypatch):
    source = tmp_path / "data"
    source.write_text("old")
    attempt = run.Attempt(tmp_path / "store", "pca", source, [], {"dataset": {"test_size": 0.3}})
    monkeypatch.setattr(run, "_active", attempt)
    run.record_input(source)
    run.record_input(source)
    source.write_text("changed")
    run.record_input(source)
    run.record_split([1, 2], [3])
    run.record_split([2, 1], [3])
    a, b, c, d = attempt.events
    assert a["sha256"] != b["sha256"]
    assert c["train"] != d["train"] and c["test"] == d["test"]
    assert attempt.start["yaml"] == {"dataset": {"test_size": 0.3}}
    monkeypatch.setattr(run, "_LIMIT", 4)
    run.record_input(source)
    assert attempt.omitted == 1
    monkeypatch.setattr(attempt, "pid", -1)
    assert not run.enabled()


def test_project_only_known_effective_overrides():
    config: dict = {"training": {"epochs": 10, "lr": 0.2}, "wgangp": {"seed": 41}, "telegram": {"seed": 44}}
    cli = run._arguments(["--epochs", "3", "--lr", "1e-4", "--seed=42", "--epochs=5"])
    assert run._effective("wgangp", config, cli) == {"training": {"epochs": 5, "lr": 0.0001}, "wgangp": {"seed": 42}}
    assert config["training"]["epochs"] == 10


def test_existing_conversion_hashes(tmp_path, monkeypatch):
    import pandas as pd
    from utils import conversion_metadata

    source = tmp_path / "source.csv"
    source.write_text("x\n2\n")
    output = tmp_path / "result.csv"
    attempt = run.Attempt(tmp_path / "store", "dataset_converter", source, [], {})
    monkeypatch.setattr(run, "_active", attempt)
    monkeypatch.setattr(conversion_metadata, "current_hardware", lambda: None)
    conversion_metadata.observed_conversion(
        lambda frame, staged: frame.to_csv(staged, index=False),
        pd.read_csv(source),
        output,
        source_metadata={"source_sha256": store.file_digest(source), "source_size_bytes": source.stat().st_size},
    )
    assert attempt.events == [
        dict(role=role, sha256=store.file_digest(path), size=path.stat().st_size)
        for role, path in (("input", source), ("output", output))
    ]


def test_optimizer_and_search_precedence():
    yaml: dict = {"training": {"beta1": 0.5, "beta2": 0.9, "lambda_gp": 10}}
    cli = run._arguments(["--beta1", ".3", "--beta2=.8", "--lambda_gp", "0"])
    assert run._effective("wgangp", yaml, cli)["training"] == {"beta1": 0.3, "beta2": 0.8, "lambda_gp": 0}
    yaml = {"dataset": {"test_size": 0.2}, "genetic_algorithm": {"cross_validation": {"n_folds": 10}}}
    cli = run._arguments(["--test-size=0.4", "--cv-folds", "3", "--n-generations", "15", "--mutpb=.1"])
    assert run._effective("genetic_algorithm", yaml, cli) == {
        "dataset": {"test_size": 0.4},
        "genetic_algorithm": {"cross_validation": {"n_folds": 3}, "n_generations": 15, "mutpb": 0.1},
    }
