"""Exercise the shared Make recipes without installing dependencies or running experiments."""

import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("make"), reason="POSIX Make")
EXPERIMENTS = (
    "main dataset_converter dataset_descriptor hyperparameters_optimization genetic_algorithm "
    "extratrees pca rfe stacking-full stacking wgangp"
).split()
OTHERS = (
    "telegram_bot comments_standardizer configuration_sections_standardizer function_order_validator "
    "function_size_reporter functions_committer imports_placement imports_scanner readme_committer "
    "standalone_comments_cleaner unused_functions_finder"
).split()
ARGS = [
    "--dataset-path",
    "data set/a.csv",
    "--process-name",
    "trial:worker",
    "--n-jobs",
    "-1",
    "--feature-sets",
    "full,pca",
    "--skip-combinations",
    "optimized||svm",
]


def launch(root, target, *options, path=None):
    return subprocess.run(
        [
            "make",
            "-s",
            "-f",
            str(ROOT / "Makefile"),
            "-o",
            "experiment-dependencies",
            "-o",
            "dependencies",
            target,
            f"PYTHON={sys.executable}",
            "CLEAR_CMD=:",
            "PREPARE_EXPERIMENT=export PREPARED=yes;",
            "ARGS=" + shlex.join(ARGS),
            *options,
        ],
        cwd=root,
        env={"PATH": path or os.environ["PATH"], "PYTHONPATH": str(ROOT), "HOME": str(root)},
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("target", EXPERIMENTS + OTHERS + ["dataset-descriptor", "all", "batch", "file", "directory"])
def test_recipe(tmp_path, target):
    name = {
        "all": "main",
        "dataset-descriptor": "dataset_descriptor",
        "stacking-full": "stacking",
        "readme_committer": "Scripts/readme_sections_committer",
    }.get(target, target)
    if target in OTHERS[1:] and "/" not in name:
        name = "Scripts/" + name
    options = []
    prefix = []
    if target in ("batch", "file", "directory"):
        name = target_name = "wgangp"
        options.append("MODE=train")
        if target != "batch":
            options.append("CSV_PATH=sample")
            if target == "directory":
                (tmp_path / "sample").mkdir()
            prefix.extend(["--csv_path", "sample"])
        prefix.extend(["--mode", "train"])
    else:
        target_name = target
    script = tmp_path / (name + ".py")
    script.parent.mkdir(exist_ok=True)
    script.write_text(
        "import json, os, sys, signal\n"
        "print(json.dumps([sys.argv, os.getcwd(), os.getenv('PREPARED'), os.getpid(), os.getsid(0),"
        " os.getpgrp(), int(signal.getsignal(signal.SIGHUP)), sys.stdin.read()]))\n"
        "print('stderr', file=sys.stderr)\n"
    )
    result = launch(tmp_path, target_name, "DETACH=True", *options)
    assert result.returncode == 0, result.stderr
    record, err = (tmp_path / "Logs" / (script.stem + ".log")).read_text().splitlines()
    argv, cwd, prepared, pid, sid, group, hup, stdin = json.loads(record)
    print(target, pid, sid, group, hup)
    assert (pid, pid, signal.SIG_IGN, "") == (sid, group, hup, stdin)
    assert Path(cwd).samefile(tmp_path) and err == "stderr"
    assert prepared == (None if target in OTHERS else "yes")
    assert Path(argv[0]).name == script.name
    if target == "stacking-full":
        assert argv[-len(ARGS) :] == ARGS
    else:
        assert argv[1:] == prefix + ARGS


@pytest.mark.parametrize("value", [None, "", "True", "False", "0", "1"])
def test_detach_presence(tmp_path, value):
    (tmp_path / "main.py").write_text("print('worker')")
    result = launch(tmp_path, "main", *([] if value is None else [f"DETACH={value}"]))
    assert result.returncode == 0, result.stderr
    assert ("worker" in result.stdout) == (not value)
    assert (tmp_path / "Logs/main.log").exists() == bool(value)


@pytest.mark.parametrize("fault", ["interpreter", "script", "log", "signal", "setup"])
def test_rejects_failed_launch(tmp_path, fault):
    options = ["DETACH=True"]
    script = tmp_path / "main.py"
    if fault == "interpreter":
        options.append("PYTHON=./missing")
    if fault == "log":
        options.append("LOG_FILE=.")
    if fault == "setup":
        options.append("PREPARE_EXPERIMENT=exit 7;")
    if fault != "script":
        script.write_text(
            "import os,signal\nos.kill(os.getpid(),signal.SIGTERM)"
            if fault == "signal"
            else "open('unexpected', 'w').close()"
        )
    result = launch(tmp_path, "main", *options)
    assert result.returncode != 0
    assert "Detached process launched" not in result.stdout
    assert not (tmp_path / "unexpected").exists()


def test_session_setup_failure(tmp_path, monkeypatch):
    from utils import detached

    def fail(*args, **kwargs):
        assert kwargs["start_new_session"]
        raise PermissionError("setsid failed")

    monkeypatch.setattr(subprocess, "Popen", fail)
    with pytest.raises(PermissionError, match="setsid"):
        detached.launch(str(tmp_path / "log"), ["main.py"])


def test_stalled_launcher_is_reaped(monkeypatch):
    import socket

    from utils import detached

    monkeypatch.setattr(detached, "STARTUP_TIMEOUT", 0.1)
    parent, peer = socket.socketpair()
    with (
        parent,
        peer,
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True) as child,
    ):
        with pytest.raises(TimeoutError):
            detached._handoff(child, parent)
        assert child.returncode == -signal.SIGKILL


def test_caller_loss_prevents_exec(tmp_path):
    import socket

    script = tmp_path / "worker.py"
    script.write_text("open('unexpected', 'w').close()")
    parent, peer = socket.socketpair()
    with (
        parent,
        peer,
        subprocess.Popen(
            [sys.executable, "-m", "utils.detached", "worker", str(peer.fileno()), str(script)],
            cwd=tmp_path,
            env={"PYTHONPATH": str(ROOT)},
            pass_fds=(peer.fileno(),),
            start_new_session=True,
            stderr=subprocess.PIPE,
        ) as child,
    ):
        peer.close()
        parent.settimeout(8)
        assert parent.recv(1) == b"R"
        parent.close()
        assert child.wait(timeout=4) != 0
    assert not (tmp_path / "unexpected").exists()


def test_fifo_never_blocks_make(tmp_path):
    (tmp_path / "Logs").mkdir()
    os.mkfifo(tmp_path / "Logs/main.log")
    (tmp_path / "main.py").write_text("print('unexpected')")
    result = launch(tmp_path, "main", "DETACH=True")
    assert result.returncode != 0
    assert "Detached process launched" not in result.stdout


def test_delayed_startup_error(tmp_path):
    (tmp_path / "main.py").write_text("import time; time.sleep(1.25); raise SystemExit(37)")
    result = launch(tmp_path, "main", "DETACH=True")
    assert result.returncode != 0
    assert "Detached process launched" not in result.stdout


def test_inherited_pipe_is_closed(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(
        "import os,sys\ntry: os.fstat(int(sys.argv[1]))\nexcept OSError: print('closed')\nelse: raise SystemExit(1)\n"
    )
    read, write = os.pipe()
    try:
        log = tmp_path / "log"
        subprocess.run(
            [sys.executable, "-m", "utils.detached", "launch", str(log), str(script), str(write)],
            pass_fds=(write,),
            cwd=ROOT,
            timeout=8,
            check=True,
        )
        assert log.read_text() == "closed\n"
    finally:
        os.close(read)
        os.close(write)


def test_without_setsid_utility(tmp_path):
    for tool in ("make", "uname", "mkdir", "basename"):
        (tmp_path / tool).symlink_to(shutil.which(tool))
    (tmp_path / "main.py").write_text("import os; assert os.getsid(0) == os.getpid()")
    assert not shutil.which("setsid", path=str(tmp_path))
    result = launch(tmp_path, "main", "DETACH=True", path=str(tmp_path))
    assert result.returncode == 0, result.stderr
