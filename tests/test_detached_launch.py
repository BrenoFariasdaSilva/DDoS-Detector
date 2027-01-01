"""Exercise the shared Make recipes without installing dependencies or running experiments."""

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


# Synthetic provenance cases exercise Make, detached workers and replay without scientific workloads.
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
    elif script in {"genetic_algorithm.py", "extratrees.py", "pca.py", "rfe.py", "wgangp.py"}:
        module = "ga_cli" if script == "genetic_algorithm.py" else f"{Path(script).stem}_cli"
        assert f"from utils.{module} import build_cli_parser" in sources[0].read_text()
        sources.append(ROOT / "utils" / f"{module}.py")
    elif script == "hyperparameters_optimization.py":
        assert "from utils.hpo_cli import build_cli_parser as parser" in sources[0].read_text()
        sources.append(ROOT / "utils/hpo_cli.py")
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
    name = f"fixture-{target}-{index}-{os.getpid()}"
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
    # Parse both levels independently. Only the controlled worker uses the Make recipe.
    preflight = (
        'owner=$(id -u) || exit 2\n'
        f'pgrep -u "$owner" -fx -- {name} >/dev/null\n'
        'case $? in 1) ;; 0) exit 1 ;; *) exit 2 ;; esac\n'
    )
    guard = preflight + shlex.join(command)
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
        # Check the actual exit branch with a harmless sentinel in place of a second launch.
        refused = subprocess.run(
            ["bash", "-c", preflight + "printf unexpected"],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
        assert refused.returncode == 1 and not refused.stdout
        assert log.read_text().splitlines() == [previous, record]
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
