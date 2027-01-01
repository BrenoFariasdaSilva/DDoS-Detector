"""Exercise the standalone WGAN-GP help boundary in a disposable standard-library checkout."""

from pathlib import Path
from shutil import copyfile
import subprocess
import sys

import pytest

_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def offline_generator(tmp_path: Path) -> Path:
    """Copy only WGAN-GP help dependencies and fail on attempts to start naming or supervision."""
    root = tmp_path / "offline generator"
    for name in (
        "wgangp.py",
        "utils/__init__.py",
        "utils/wgangp_cli.py",
        "utils/oom_policy.py",
        "utils/boot_policy.py",
        "utils/provenance_options.py",
        "Scripts/help_pages.py",
        "Scripts/help_arguments.py",
        "Scripts/help_recovery.py",
        "Scripts/parser_metadata.py",
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(_ROOT / name, root / name)
    for source in (_ROOT / "Scripts").glob("help_wgangp*.py"):
        copyfile(source, root / "Scripts" / source.name)
    for name in ("setproctitle.py", "utils/oom_supervisor.py", "torch.py", "yaml.py"):
        (root / name).write_text('raise AssertionError("unexpected WGAN-GP startup import")\n', encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("argv", "diagnostic"),
    [
        (("--help",), ""),
        (("-h",), ""),
        (("--he",), ""),
        (("--hel",), ""),
        (("--mode", "train", "--config", "missing settings.yaml", "--help"), ""),
        (("--h",), "ambiguous option"),
        (("--help=bad",), "ignored explicit argument"),
    ],
)
def test_wgangp_offline(offline_generator: Path, argv: tuple[str, ...], diagnostic: str) -> None:
    """Require complete WGAN-GP details or native parser errors without changing even the copied sources."""
    from Scripts.help_wgangp import options, section

    def contents() -> dict[Path, bytes | None]:
        """Capture directories, bytecode and file contents around one isolated generator help request."""
        return {p: p.read_bytes() if p.is_file() else None for p in offline_generator.rglob("*")}

    before = contents()
    result = subprocess.run(
        [sys.executable, "-S", "-W", "error", "wgangp.py", *argv],
        cwd=offline_generator,
        env={"PYTHONUTF8": "1", "LC_ALL": "C"},
        capture_output=True,
        encoding="utf-8",
        timeout=15,
    )
    assert contents() == before
    if diagnostic:
        assert result.returncode == 2 and not result.stdout
        assert diagnostic in result.stderr
        return
    assert result.returncode == 0 and not result.stderr
    assert result.stdout.startswith("usage: wgangp.py")
    assert result.stdout.endswith("\nArgument details\n" + section(options()) + "\n")
