"""Exercise Make validation failures and launchers without production workloads."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
MAKE = shutil.which("make")


@pytest.mark.skipif(MAKE is None, reason="GNU Make is required for Makefile integration checks")
@pytest.mark.parametrize(
    "target",
    [
        "check-syntax",
        "check-lint",
        "check-format",
        "check-types",
        "check-dependencies",
        "fix-style",
    ],
)
def test_quality_target_propagates_interpreter_failure(tmp_path: Path, target: str) -> None:
    """A failed check must never become a successful Make target."""
    assert MAKE is not None
    missing_interpreter = tmp_path / "missing-python"
    result = subprocess.run(
        [MAKE, target, f"PYTHON={missing_interpreter}", f"VENV={tmp_path}"],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert str(missing_interpreter) in result.stdout + result.stderr


@pytest.mark.skipif(
    MAKE is None or os.name != "posix",
    reason="The detached Make launcher is POSIX-only",
)
@pytest.mark.parametrize("exit_code", [0, 37])
def test_detached_launcher_quotes_arguments_and_reports_startup_failure(tmp_path: Path, exit_code: int) -> None:
    """Use only a bounded fixture process and a temporary log directory."""
    assert MAKE is not None
    script = tmp_path / "fixture worker.py"
    script.write_text(
        f"import json, sys\nprint(json.dumps(sys.argv[1:]), flush=True)\nraise SystemExit({exit_code})\n",
        encoding="utf-8",
    )
    extra_makefile = tmp_path / "fixture.mk"
    extra_makefile.write_text(
        'fixture-launch:\n\t$(call RUN_AND_LOG,"$(FIXTURE_SCRIPT)" "argument with spaces" "--name=value")\n',
        encoding="utf-8",
    )
    log_directory = tmp_path / "logs with spaces"
    log_directory.mkdir()
    result = subprocess.run(
        [
            MAKE,
            "--silent",
            "-f",
            str(REPOSITORY / "Makefile"),
            "-f",
            str(extra_makefile),
            "fixture-launch",
            "DETACH=1",
            f"PYTHON={sys.executable}",
            f"FIXTURE_SCRIPT={script}",
            f"LOG_DIR={log_directory}",
        ],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert (result.returncode == 0) == (exit_code == 0), result.stderr
    log_file = log_directory / "fixture worker.log"
    assert json.loads(log_file.read_text(encoding="utf-8")) == [
        "argument with spaces",
        "--name=value",
    ]
    assert ("Detached process launched" in result.stdout) == (exit_code == 0)


@pytest.mark.skipif(
    shutil.which("bash") is None,
    reason="Bash is required for the dataset download script",
)
@pytest.mark.parametrize("fail_download", [False, True])
def test_dataset_downloads_keep_destinations_and_stop_on_failure(tmp_path: Path, fail_download: bool) -> None:
    """Replace network and extraction commands while executing the real script."""
    command_directory = tmp_path / "bin"
    command_directory.mkdir()
    for command in ("wget", "unzip"):
        executable = command_directory / command
        executable.write_text(
            "#!/bin/bash\n"
            "printf \"%s:%s:%s\\n\" \"$(basename \"$0\")\" \"$PWD\" \"$*\" >> \"$DDOS_DOWNLOAD_TEST_LOG\"\n"
            "if [[ \"$(basename \"$0\")\" == wget && \"$DDOS_DOWNLOAD_TEST_FAIL\" == 1 ]]; then exit 13; fi\n",
            encoding="utf-8",
        )
        executable.chmod(0o755)
    log_file = tmp_path / "commands.log"
    environment = dict(
        os.environ,
        PATH=str(command_directory) + os.pathsep + os.environ["PATH"],
        DDOS_DOWNLOAD_TEST_LOG=str(log_file),
        DDOS_DOWNLOAD_TEST_FAIL="1" if fail_download else "0",
    )
    result = subprocess.run(
        ["bash", str(REPOSITORY / "download_datasets.sh")],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    commands = log_file.read_text(encoding="utf-8").splitlines()
    if fail_download:
        assert result.returncode == 13
        assert len(commands) == 1
        assert commands[0].startswith("wget:")
    else:
        assert result.returncode == 0, result.stderr
        assert len(commands) == 6
        assert all(commands[index].startswith("wget:") for index in (0, 2, 4))
        assert all(commands[index].startswith("unzip:") for index in (1, 3, 5))
        assert "CSV-01-12.zip" in commands[0]
        assert "CSV-03-11.zip" in commands[2]
        assert "GeneratedLabelledFlows.zip" in commands[4]
        assert str(tmp_path / "Datasets" / "CICDDoS2019") in commands[0]
        assert str(tmp_path / "Datasets" / "CICDDoS2019") in commands[2]
        assert str(tmp_path / "Datasets" / "CICIDS2017") in commands[4]


@pytest.mark.skipif(MAKE is None or os.name != "posix", reason="The detached Make launcher is POSIX-only")
def test_detached_launcher_returns_while_fixture_is_running(tmp_path: Path) -> None:
    """Release and finish the synthetic worker after Make has returned."""
    import time

    assert MAKE is not None
    script = tmp_path / "worker.py"
    release = tmp_path / "release"
    script.write_text(
        "import pathlib, sys, time\n"
        "print('ready', flush=True)\n"
        "deadline = time.monotonic() + 8\n"
        "while not pathlib.Path(sys.argv[1]).exists() and time.monotonic() < deadline: time.sleep(0.01)\n"
        "print('complete', flush=True)\n",
        encoding="utf-8",
    )
    extra_makefile = tmp_path / "fixture.mk"
    extra_makefile.write_text(
        'fixture-launch:\n\t$(call RUN_AND_LOG,"$(FIXTURE_SCRIPT)" "$(RELEASE)")\n',
        encoding="utf-8",
    )
    log_file = tmp_path / "worker.log"
    log_file.write_text("previous\n", encoding="utf-8")
    try:
        result = subprocess.run(
            [
                MAKE,
                "--silent",
                "-f",
                str(REPOSITORY / "Makefile"),
                "-f",
                str(extra_makefile),
                "fixture-launch",
                "DETACH=1",
                f"PYTHON={sys.executable}",
                f"FIXTURE_SCRIPT={script}",
                f"RELEASE={release}",
                f"LOG_DIR={tmp_path}",
            ],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        assert result.returncode == 0, result.stderr
        assert log_file.read_text(encoding="utf-8") == "previous\nready\n"
    finally:
        release.touch()
    deadline = time.monotonic() + 3
    while "complete\n" not in log_file.read_text(encoding="utf-8") and time.monotonic() < deadline:
        time.sleep(0.01)
    assert log_file.read_text(encoding="utf-8") == "previous\nready\ncomplete\n"


@pytest.mark.skipif(MAKE is None, reason="GNU Make is required for Makefile integration checks")
def test_fix_style_formats_ga_sources(tmp_path: Path) -> None:
    """Exercise real formatters only in an isolated, staged Git fixture."""
    assert MAKE is not None
    (tmp_path / "Makefile").write_bytes((REPOSITORY / "Makefile").read_bytes())
    (tmp_path / "pyproject.toml").write_bytes((REPOSITORY / "pyproject.toml").read_bytes())
    protected_paths = [
        tmp_path / "genetic_algorithm.py",
        tmp_path / "utils" / "ga_execution.py",
        tmp_path / "utils" / "ga_performance.py",
    ]
    for path in protected_paths:
        path.parent.mkdir(exist_ok=True)
        path.write_text("value=1\n", encoding="utf-8")
    other_source = tmp_path / "other.py"
    other_source.write_text("other=2\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "--", "genetic_algorithm.py", "utils/ga_execution.py", "utils/ga_performance.py", "other.py"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    result = subprocess.run(
        [MAKE, "--silent", "fix-style", f"PYTHON={sys.executable}", f"VENV={tmp_path}"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(path.read_text(encoding="utf-8") == "value = 1\n" for path in protected_paths)
    assert other_source.read_text(encoding="utf-8") == "other = 2\n"


@pytest.mark.skipif(MAKE is None, reason="GNU Make is required")
@pytest.mark.parametrize(
    "target", ["check-build", "dev-dependencies", "experiment-dependencies", "fix-style", "generate_requirements"]
)
def test_make_reuses_spaced_environment(tmp_path: Path, target: str) -> None:
    """An existing absolute directory must satisfy every environment prerequisite."""
    assert MAKE is not None
    environment = tmp_path / "My Files" / "project venv"
    environment.mkdir(parents=True)
    output = subprocess.check_output(
        [MAKE, "-n", "-f", str(REPOSITORY / "Makefile"), target, f"VENV={environment}"], cwd=tmp_path, text=True
    )
    assert str(environment) in output
    assert "-m venv" not in output
    assert "--upgrade pip" not in output


@pytest.mark.skipif(MAKE is None or os.name != "posix", reason="Requires GNU Make and POSIX executable fixtures")
@pytest.mark.parametrize("directory", ["venv", "My Files/project  venv"])
def test_make_venv_lifecycle(tmp_path: Path, directory: str) -> None:
    """Exercise creation and cleanup offline with sentinels at every split path."""
    assert MAKE is not None
    project = tmp_path / "project files"
    project.mkdir()
    shutil.copyfile(REPOSITORY / "Makefile", project / "Makefile")
    environment = project / directory
    bootstrap = project / "bootstrap python"
    bootstrap.write_text(
        '#!/bin/sh\nset -eu\n[ "$#" = 3 ] && [ "$1" = -m ] && [ "$2" = venv ] || exit 41\n'
        'printf "%s\\n" "$3" >> creations\nmkdir -p "$3/bin"\n'
        'cp tool "$3/bin/python3"\ncp tool "$3/bin/pip"\n',
        encoding="utf-8",
    )
    tool = project / "tool"
    tool.write_text('#!/bin/sh\nprintf "%s\\n" "$*"\n', encoding="utf-8")
    for script in (bootstrap, tool):
        script.chmod(0o755)
    # Never let a parent Make invocation direct fixture cleanup to a real environment.
    env = {"PATH": os.environ["PATH"]}
    command = [MAKE, "-s", f"PYTHON_CMD={bootstrap}"]
    sentinels = []
    if directory != "venv":
        command.append(f"VENV={directory}")
        for part in directory.split():
            sentinel = project / part / "keep"
            sentinel.parent.mkdir(parents=True)
            sentinel.write_text("untouched", encoding="utf-8")
            sentinels.append(sentinel)

    for _ in range(2):
        output = subprocess.check_output(
            [*command, "-j2", "check-dependencies", "generate_requirements"], cwd=project, env=env, text=True
        )
        assert "-m pip check" in output
        assert (project / "requirements.txt").read_text(encoding="utf-8") == "freeze\n"
    assert (project / "creations").read_text(encoding="utf-8").splitlines() == [directory]
    assert environment.is_dir()
    subprocess.run([*command, "clean"], cwd=project, env=env, check=True)
    assert not environment.exists()
    for sentinel in sentinels:
        assert sentinel.read_text(encoding="utf-8") == "untouched"
