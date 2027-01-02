"""Exercise the reviewer and benchmark help paths without installing workers or providing source data."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from Scripts import help_benchmark, help_reproduction, reproduction
from Scripts.help_arguments import render_arguments
from Scripts.help_probe import state
from utils import benchmark_options


def _inspect(
    tmp_path: Path, module: str, notes: str, direct: list[str], forwarded: str, utilities: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    """Launch an isolated module with only parser dependencies and reject any filesystem mutation."""
    for package, modules in (
        (
            "Scripts",
            (module, notes, "help_recovery", "help_arguments", "help_pages", "parser_metadata"),
        ),
        ("utils", ("__init__", "provenance_options", *utilities)),
    ):
        folder = tmp_path / package
        folder.mkdir()
        for name in modules:
            shutil.copyfile(reproduction.ROOT / package / f"{name}.py", folder / f"{name}.py")
    before = state(tmp_path)
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-W", "error", "-m", f"Scripts.{module}", *direct],
        env={"HOME": str(tmp_path), "ARGS": forwarded, "PATH": "", "COLUMNS": "80"},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert state(tmp_path) == before
    return result


@pytest.mark.parametrize(
    "direct,forwarded",
    [
        (["--help"], ""),
        (["-h"], ""),
        ([reproduction.CREATE, "--help"], ""),
        ([reproduction.VERIFY], "-h"),
        ([reproduction.CREATE, "--config", "absent profile"], "--help"),
        ([], "reproduction-verify --reproduction-extract 'new tree' --help"),
    ],
)
def test_offline(tmp_path: Path, direct: list[str], forwarded: str) -> None:
    """Match the full module response without YAML, archive workers, configuration or writes."""
    result = _inspect(tmp_path, "reproduction", "help_reproduction", direct, forwarded)
    assert result.returncode == 0 and not result.stderr, result.stderr
    parser = reproduction.build_parser(help_reproduction.ENTRY)
    arguments = help_reproduction.options(parser)
    assert result.stdout.endswith(render_arguments(parser, arguments.snapshot, arguments.notes) + "\n")
    assert "No upload" in result.stdout and "absent profile" not in result.stdout
    for key in ("reproduction.archive", "reproduction.extract", "provenance.enabled", "provenance.directory"):
        assert key in result.stdout


def test_missing_note() -> None:
    """Reject an omitted recording control even if the native declaration remains unchanged."""
    parser = reproduction.build_parser(help_reproduction.ENTRY)
    arguments = help_reproduction.options(parser)
    with pytest.raises(ValueError):
        render_arguments(parser, arguments.snapshot, arguments.notes[:-1])


@pytest.mark.parametrize(
    "direct,forwarded,success",
    [
        (["--help"], "", True),
        (["-h"], "", True),
        (["--config", "absent profile"], "--help", True),
        ([], "--benchmark-profile installation --demo-assets 'offline cache' -h", True),
        (["--benchmark-warmups", "0", "--help"], "", True),
        ([], "--help=1", False),
        (["--benchmark-workers", "1,,2"], "--help", False),
    ],
)
def test_benchmark_help(tmp_path: Path, direct: list[str], forwarded: str, success: bool) -> None:
    """Keep direct and forwarded inspection independent of YAML, psutil, measurement and bootstrap code."""
    result = _inspect(
        tmp_path,
        "benchmark_pipeline",
        "help_benchmark",
        direct,
        forwarded,
        ("benchmark_options", "wgangp_benchmark_resources"),
    )
    if not success:
        assert result.returncode == 2 and "error:" in result.stderr and not result.stdout
        return
    assert result.returncode == 0 and not result.stderr, result.stderr
    assert "absent profile" not in result.stdout and "offline cache" not in result.stdout
    for key in benchmark_options.LIMITS:
        assert "benchmark." + key in result.stdout and "--benchmark-" + key.replace("_", "-") in result.stdout
    arguments = help_benchmark.options(benchmark_options.build_parser(help_benchmark.ENTRY))
    assert result.stdout.endswith(render_arguments(arguments.parser, arguments.snapshot, arguments.notes) + "\n")


def test_missing_limit() -> None:
    """Omitting even one dynamically registered limit must invalidate the argument section."""
    parser = benchmark_options.build_parser(help_benchmark.ENTRY)
    arguments = help_benchmark.options(parser)
    incomplete = tuple(note for note in arguments.notes if note.key != ("--benchmark-seconds",))
    with pytest.raises(ValueError):
        render_arguments(parser, arguments.snapshot, incomplete)
