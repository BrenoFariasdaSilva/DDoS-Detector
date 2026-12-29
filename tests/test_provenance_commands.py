"""Synthetic Make compatibility cases. No user command files or experiment code are run."""

import ast
from functools import cache
import json
import os
from pathlib import Path
import select
import shlex
import shutil
import signal
import subprocess
import sys
import time

import pytest

from utils.boot_context import _arguments
from utils.provenance_options import load_settings

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("make"), reason="POSIX Make")
COUNTS = {
    "stacking-full": 11,
    "stacking": 2,
    "wgangp": 5,
    "genetic_algorithm": 1,
    "extratrees": 1,
    "rfe": 1,
    "pca": 1,
    "hyperparameters_optimization": 1,
}
CASES = [(target, index) for target, count in COUNTS.items() for index in range(count)]
WORKER = """
import json, os, sys
from utils.oom_restart import capture_execution_context
if sys.platform == "linux" and os.getenv("FIXTURE_VIEWER") == "1":
    from setproctitle import setproctitle
    setproctitle(sys.argv[sys.argv.index("--process-name") + 1])
print(json.dumps([capture_execution_context(__file__)["argv"], os.getpid(), os.getsid(0),
                  os.getpgrp(), os.environ["PYTHONUNBUFFERED"], sys.stdin.read()]))
"""
VIEWER_WORKER = """
import time
from pathlib import Path
deadline = time.monotonic() + 15
while not Path("viewer-returned").exists() and time.monotonic() < deadline:
    time.sleep(0.05)
if Path("viewer-returned").exists():
    print("worker still running")
"""


@cache
def _options(script):
    """Inspect registrations without importing training modules."""
    sources = [ROOT / script]
    if script == "stacking.py":
        sources.append(ROOT / "utils/stacking/cli_config.py")
    calls = [node for path in sources for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.Call)]
    assert any(isinstance(call.func, ast.Name) and call.func.id == "add_oom_recovery_arguments" for call in calls)
    return {
        arg.value
        for call in calls
        if isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument"
        for arg in call.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    }


def _fixture(root, target, index, *, viewer=False):
    name = f"fixture-{target}-{index}"
    script = target.removesuffix("-full") + ".py"
    (root / script).write_text(WORKER + (VIEWER_WORKER if viewer else ""))
    (root / "test config.yaml").write_text("provenance: {enabled: true}")
    args = ["--config", "test config.yaml", "--process-name", name, "--disable-provenance"]
    if target.startswith("stacking"):
        args.extend(["--n-jobs", "1", "--skip-combinations", "optimized||svm"])
    if target == "stacking" and index == 1:
        args.extend(["--rerun-cached-experiments", "2"])
    if target == "wgangp" and index == 4:
        args.append("--force-regenerate-samples")
    log = root / "Logs" / (name + ".log")
    log.parent.mkdir()
    log.write_text("previous record\n")
    command = [
        "make",
        "-s",
        "-f",
        str(ROOT / "Makefile"),
        "-o",
        "experiment-dependencies",
        target,
        f"PYTHON={sys.executable}",
        "CLEAR_CMD=:",
        "PREPARE_EXPERIMENT=:;",
        "ARGS=" + shlex.join(args),
        "DETACH=True",
        "LOG_FILE=" + log.name,
    ]
    env = {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(ROOT),
        "HOME": str(root),
        "TMPDIR": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "FIXTURE_VIEWER": "1" if viewer else "0",
    }
    # Parse both levels independently. The synthetic guard is never executed.
    guard = (
        'owner=$(id -u) || exit 2\n'
        f'pgrep -u "$owner" -fx -- {name} >/dev/null\n'
        'case $? in 1) ;; 0) exit 1 ;; *) exit 2 ;; esac\n'
        + shlex.join(command)
    )
    monitor = ["tail", "-F", str(log)]
    wrapper = shlex.join(["bash", "-c", guard]) + " && " + shlex.join(monitor)
    for snippet in (guard, wrapper):
        subprocess.run(["bash", "-n"], input=snippet, text=True, env=env, check=True, cwd=root)
    result = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert f"Detached process launched | Log: ./Logs/{log.name}" in result.stdout
    previous, record = log.read_text().splitlines()
    assert previous == "previous record"
    argv, pid, sid, group, buffering, stdin = json.loads(record)
    assert pid == sid == group and sid != os.getsid(0)
    if viewer and sys.platform == "linux":
        # The duplicate guard must take its refusal branch while the same user's worker is alive.
        duplicate = subprocess.run(
            ["pgrep", "-u", str(os.getuid()), "-fx", "--", name], capture_output=True, text=True, timeout=5
        )
        assert duplicate.returncode == 0 and str(pid) in duplicate.stdout.splitlines()
    assert (buffering, stdin) == ("1", "")
    forwarded = _arguments(argv, root / script, root)
    assert forwarded[-len(args) :] == args
    assert forwarded.count("--disable-provenance") == 1
    assert ("--enable-augmentation" in forwarded) == (target == "stacking-full")
    assert "--enable-provenance" not in forwarded
    assert all(
        arg.split("=")[0] in _options(script)
        for arg in forwarded
        if arg.startswith("--") and arg != "--disable-provenance"
    )
    producer = "extra_trees" if target == "extratrees" else Path(script).stem
    assert load_settings(script, producer, forwarded)[0].enabled is False
    (root / "test config.yaml").write_text("provenance: {enabled: false}")
    overridden = ["--enable-provenance" if arg == "--disable-provenance" else arg for arg in forwarded]
    assert load_settings(script, producer, overridden)[0].enabled is True
    return log, monitor


@pytest.mark.parametrize("target,index", CASES)
def test_synthetic_make_handoff(tmp_path, monkeypatch, target, index):
    monkeypatch.chdir(tmp_path)
    _fixture(tmp_path, target, index)


def test_viewer_interrupt_preserves_detached_worker(tmp_path, monkeypatch):
    """Exercise a disposable foreground tail on Linux CI and local POSIX hosts."""
    monkeypatch.chdir(tmp_path)
    log, monitor = _fixture(tmp_path, "stacking", 0, viewer=True)
    with subprocess.Popen(monitor, stdout=subprocess.PIPE, start_new_session=True) as viewer:
        try:
            assert viewer.stdout is not None
            assert select.select([viewer.stdout], [], [], 5)[0]
            assert viewer.stdout.readline() == b"previous record\n"
        finally:
            viewer.send_signal(signal.SIGINT)
            viewer.wait(timeout=5)
        assert viewer.returncode in (-signal.SIGINT, 128 + signal.SIGINT)
    (tmp_path / "viewer-returned").touch()
    deadline = time.monotonic() + 5
    while "worker still running" not in log.read_text():
        assert time.monotonic() < deadline, "no worker output after interrupting the viewer"
        time.sleep(0.05)
