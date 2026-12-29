"""Exercise real restart and cancellation on synthetic data without signalling another job."""

import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest
import yaml

import demo_recovery as recovery
from utils import provenance_store as store
from utils.configuration import parse_yaml
from utils.demo_recovery import checkpoint, publish, worker


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Use a separate home and exercise inherited production environment isolation."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("DDOS_DETECTOR_BOOT_RUN_ID", "must-not-propagate")
    monkeypatch.setenv("DDOS_DETECTOR_AUTO_RESTART_ATTEMPT", "99")
    return tmp_path


def test_real_restart(home):
    """Validate actual fit counts, durable checkpoints, cancellation and profile binding."""
    outcome = recovery.run([])
    work = Path(outcome["directory"])
    assert json.loads((work / "verified.json").read_bytes()) == outcome
    assert outcome["completed"] == 2 and outcome["preserved"] == outcome["pending_at_restart"] == 1
    assert (
        outcome["cancelled_pending"] == 1
        and outcome["pending"] == outcome["repeated"] == outcome["cancelled_restarts"] == 0
    )
    assert outcome["launches"] == {"control": 1, "restart": 2, "cancel": 1}
    assert outcome["manifests"] == 6
    events = outcome["outcomes"]
    assert events["cancel"]["events"][-1]["event"] == "cancelled" and events["cancel"]["status"] == 130
    assert events["restart"]["events"][-1]["event"] == "recovered"
    records = store.verify(home / ".local/state/ddos-detector/provenance", "strict")
    assert records["completed"] == 5 and records["cached"] == 1
    assert not list(work.rglob("*.lock"))
    assert not list(work.rglob("ddos-oom-*"))
    assert not list(work.rglob("*.pkl"))
    assert not (work / "cancel/results/v1-small").exists()

    altered = copy.deepcopy(events)
    altered["restart"]["events"][-1]["execution_id"] = "different"
    with pytest.raises(ValueError, match="logical"):
        recovery.verify(work, "tiny", altered, True)

    for filename, field, bad in [
        ("attempt-1-tiny.json", "fits", 1),
        ("attempt-1-small.json", "session", 0),
        ("attempt-0-tiny.json", "hashes", {}),
        (
            "attempt-1-small.json",
            "manifest",
            json.loads((work / "restart/attempt-0-tiny.json").read_bytes())["manifest"],
        ),
    ]:
        path = work / "restart" / filename
        original = path.read_bytes()
        path.write_text(json.dumps({**json.loads(original), field: bad}))
        with pytest.raises(ValueError):
            recovery.verify(work, "tiny", events, True)
        path.write_bytes(original)

    path = work / "restart/results/v1-tiny"
    with store._directory(path) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            checkpoint(path)
    (path / "cache.bak.csv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Backup"):
        recovery.verify(work, "tiny", events, True)
    (work / "control/attempt-0-tiny.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        recovery.verify(work, "tiny", events, True)


def test_make_disabled_and_quoted_paths(home):
    """A producer opt-out survives a real managed retry without any manifest dependency."""
    root = home / "private runs"
    config = home / "profile selection.yaml"
    config.write_text("demo_recovery: {first_profile: tiny}\nprovenance: {enabled: true, directory: /}")
    args = f'ARGS=--recovery-output "{root}" --config "{config}" --first-profile small --disable-provenance'
    run = subprocess.run(
        ["make", "--no-print-directory", "demo-recovery", f"PYTHON_CMD={sys.executable}", args],
        env={**os.environ, "MAKEFLAGS": "", "MFLAGS": ""},
        cwd=recovery.ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert Path(report["directory"]).parent == root and report["first_profile"] == "small"
    assert report["manifests"] == report["repeated"] == report["pending"] == report["cancelled_restarts"] == 0
    assert report["preserved"] == 1 and report["completed"] == 2
    assert not list(home.rglob("started.json"))


def test_precedence(home):
    """Apply explicit settings first and preserve unrelated training options."""
    path = home / "config.yaml"
    path.write_text("dataset: {seed: 0}")
    assert recovery.options([])[3].enabled
    settings = dict(
        dataset=dict(seed=0),
        demo_recovery=dict(output="here", first_profile="small", worker_seconds=9),
        provenance=dict(enabled=False),
    )
    path.write_text(yaml.safe_dump(settings))
    assert parse_yaml(path.read_text(), yaml.safe_load) == {"dataset": {"seed": 0}}
    root, first, seconds, settings0 = recovery.options([])
    assert (root, first, seconds, settings0.enabled) == (home / "here", "small", 9, False)
    root, first, seconds, settings1 = recovery.options(
        [
            "--config",
            str(path),
            "--first-profile",
            "tiny",
            "--worker-seconds",
            "30",
            "--recovery-output",
            "new",
            "--enable-provenance",
        ]
    )
    assert (root, first, seconds, settings1.enabled) == (home / "new", "tiny", 30, True)


@pytest.mark.parametrize(
    "value",
    [
        "[]",
        "{worker_seconds: 0}",
        "{worker_seconds: 121}",
        "{worker_seconds: true}",
        "{first_profile: invalid}",
        "{output: /}",
        "{output: ''}",
        "{typo: 1}",
    ],
)
def test_invalid_yaml(home, value):
    """Reject ambiguous or unbounded settings before starting a worker."""
    (home / "config.yaml").write_text("demo_recovery: " + value)
    with pytest.raises(ValueError):
        recovery.options([])


@pytest.mark.parametrize(
    "flags",
    ["--first-profile tiny --first-profile small", "--enable-provenance --disable-provenance", "--worker-seconds nan"],
)
def test_invalid_cli(home, flags):
    """Conflicting arguments must not trigger a supervisor."""
    with pytest.raises(SystemExit) as error:
        recovery.options(flags.split())
    assert error.value.code == 2


def test_parent_cancel(home, monkeypatch):
    """Simulate an external cancel without sending a signal to any process."""
    previous = signal.getsignal(signal.SIGINT)

    class Parent:
        def __init__(self, *args, **kwargs):
            assert kwargs["start_new_session"]
            assert not any(k.startswith("DDOS_DETECTOR_") for k in kwargs["env"])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            assert (home / "restart/stop").exists()

        def communicate(self, timeout):
            handler = signal.getsignal(signal.SIGINT)
            assert callable(handler)
            handler(signal.SIGINT, None)
            return "", ""

    monkeypatch.setattr(subprocess, "Popen", Parent)
    with pytest.raises(SystemExit) as error:
        recovery.scenario(home / "restart", "tiny", 10, recovery.options([])[3])
    assert error.value.code == 130 and signal.getsignal(signal.SIGINT) == previous


def test_receipt_is_immutable(home, monkeypatch):
    """Duplicate checkpoints and unsupervised fixture workers are refused."""
    publish("attempt.json", {"n": 1})
    with pytest.raises(ValueError, match="Repeated"):
        publish("attempt.json", {"n": 2})
    assert json.loads((home / "attempt.json").read_bytes()) == {"n": 1}
    monkeypatch.delenv("DDOS_DETECTOR_OOM_SUPERVISED", raising=False)
    with pytest.raises(ValueError, match="supervisor"):
        worker("restart", "tiny", "10")
