"""Exercise Make launchers with bounded results in an isolated working directory."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(shutil.which("make") is None, reason="GNU Make is required for Makefile integration checks")
def test_make_targets(tmp_path: Path) -> None:
    """Preserve literal arguments, propagate errors and avoid all experiment launchers."""
    repo = Path(__file__).resolve().parents[1]
    executable = shutil.which("make")
    assert executable
    directory = tmp_path / "saved $results; literal" / "Stacking"
    directory.mkdir(parents=True)
    (directory / "sample_Results.csv").write_text(
        "model_name,feature_set,execution_mode,accuracy\ncustom,all,combined_files,0.5\n"
    )
    (tmp_path / "ablation").mkdir()

    def run(target: str, args: str = "", dry: bool = False) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                executable,
                "-f",
                str(repo / "Makefile"),
                *(["-n"] if dry else []),
                target,
                f"PYTHON={sys.executable}",
                f"ARGS={args}",
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(repo), "PYTHONWARNINGS": "error"},
            capture_output=True,
            text=True,
            check=False,
        )

    args = '--dataset-path "saved $results; literal" --output-dir reports --no-plots'
    for suffix in (
        "",
        "-help",
        "-dry-run",
        "-coverage",
        "-missing",
        "-force",
        "-snapshots",
        "-resources",
        "-resource-history",
        "-storage",
        "-verify",
        "-cross-dataset",
        "-cleanup-dry-run",
        "-cleanup",
        "-test",
    ):
        target = "ablation" + suffix
        preview = run(target, dry=True)
        assert preview.returncode == 0
        assert "service_setup" not in preview.stdout and "pip install" not in preview.stdout
        if suffix == "-test":
            assert "pytest" in preview.stdout
            continue
        result = run(target, args)
        assert result.returncode == 0 and not result.stderr, result.stderr
        assert result.stdout.strip()
    pointer = next(p for p in (tmp_path / "reports").rglob("current.json") if p.parent.name != "resources")
    version = json.loads(pointer.read_bytes())["snapshot"]
    for target in ("ablation-pin", "ablation-unpin"):
        assert run(target, args + " --snapshot-id " + version).returncode == 0
        assert run(target, args).returncode != 0
    assert run("ablation", '--config "missing file"').returncode != 0
    assert run("ablation", '--config "unfinished').returncode != 0
